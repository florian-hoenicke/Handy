//! Robust Parakeet TDT transcription: overlapped windows merged by word
//! timestamps, plus a gap-repair pass for phrases the model silently drops.
//!
//! Background (measured on real dictations, see handy-rescue/eval):
//! * Parakeet TDT 0.6B cannot take arbitrarily long input, so long recordings
//!   are windowed. Concatenating the text of 1 s-overlap windows (the previous
//!   approach) duplicated words at every boundary ("…much better. And it's much
//!   better") and cut words in half at hard window edges.
//! * Independently of windowing, Parakeet sometimes emits nothing for a whole
//!   phrase — most visibly the last sentence of a recording ("the end gets cut
//!   off"). Whether it happens depends chaotically on window start and padding,
//!   so it cannot be tuned away; it has to be detected and repaired.
//!
//! Algorithm
//! 1. Pad the buffer with 0.5 s of silence (transducers can swallow the final
//!    token when audio ends abruptly).
//! 2. Transcribe overlapping windows (`WINDOW_S`, `OVERLAP_S`) with word-level
//!    timestamps. Each word is kept only from the window whose "own" region
//!    contains the word's *start* time (overlap split in the middle). Start times
//!    are used because Parakeet's word *end* times absorb any following pause.
//! 3. Gap repair: between consecutive kept words (and after the last word) find
//!    spans that are long and clearly voiced by an adaptive energy detector, yet
//!    contain no recognised word. Re-transcribe just that span with a little
//!    context (retrying different trailing pads if the model returns nothing) and
//!    splice in the words that fall inside the gap.
//!
//! The engine is abstracted as a closure so the logic is unit-testable.

use anyhow::Result;

pub const SAMPLE_RATE: usize = 16_000;
pub const WINDOW_S: f32 = 28.0;
pub const OVERLAP_S: f32 = 6.0;
pub const TAIL_PAD_S: f32 = 0.5;

/// Minimum length of an unexplained span, and minimum voiced time inside it,
/// before we assume Parakeet dropped speech there.
const GAP_MIN_S: f32 = 0.8;
const GAP_MIN_VOICED_S: f32 = 0.7;
/// A word's own audio is assumed to occupy at most this long after its start.
const WORD_SPAN_S: f32 = 0.8;
/// Trailing-silence pads tried, in order, when re-transcribing a gap.
const REPAIR_PADS_S: [f32; 3] = [0.5, 1.0, 0.0];

/// One recognised word: absolute start time (seconds) and text (with any
/// punctuation the model attached).
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    pub start: f32,
    pub text: String,
}

fn secs(samples: usize) -> f32 {
    samples as f32 / SAMPLE_RATE as f32
}

fn samples(secs: f32) -> usize {
    (secs.max(0.0) * SAMPLE_RATE as f32) as usize
}

/// `[start, end)` windows over `n` samples: length `win`, consecutive windows
/// overlap by `ov`, the last window ends exactly at `n`, and no window is
/// contained in its predecessor.
pub fn window_ranges(n: usize, win: usize, ov: usize) -> Vec<(usize, usize)> {
    assert!(ov < win, "overlap must be shorter than the window");
    let mut v = Vec::new();
    let mut s = 0;
    loop {
        let e = if n - s <= win { n } else { s + win };
        v.push((s, e));
        if e == n {
            break;
        }
        s += win - ov;
    }
    v
}

/// Per-10 ms voiced/unvoiced decision with an adaptive threshold (40 % of the
/// way from the 10th to the 90th energy percentile, in dB). Speech in a dictation
/// sits ~30-40 dB above the noise floor, so this is robust without a VAD model.
pub fn voiced_mask(audio: &[f32]) -> Vec<bool> {
    let fr = SAMPLE_RATE / 100;
    if audio.len() < fr {
        return vec![];
    }
    let e: Vec<f32> = audio
        .chunks(fr)
        .map(|c| 10.0 * (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32 + 1e-12).log10())
        .collect();
    let mut sorted = e.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f32| sorted[((sorted.len() - 1) as f32 * p) as usize];
    let (floor, speech) = (pct(0.10), pct(0.90));
    if speech - floor < 6.0 {
        // No real dynamic range (silence, constant tone, test signal): don't
        // claim anything is voiced, so repair never fires on noise.
        return vec![false; e.len()];
    }
    let thr = floor + 0.4 * (speech - floor);
    e.iter().map(|&x| x > thr).collect()
}

/// Pauses at least this long are shortened...
pub const SILENCE_MIN_S: f32 = 1.5;
/// ...to this much silence on each side of the cut (so a 10 s pause becomes
/// 0.8 s: still a clear pause for punctuation, but no time spent decoding it).
pub const SILENCE_KEEP_S: f32 = 0.4;
/// A 10 ms frame counts as silent only if it is at most this far above the
/// recording's noise floor...
const SILENCE_ABOVE_FLOOR_DB: f32 = 18.0;
/// ...and at least this far below its typical speech level. Whispering sits
/// well above the floor (~25 dB in Florian's recordings), so it is kept.
const SILENCE_BELOW_SPEECH_DB: f32 = 25.0;

fn frame_db(audio: &[f32]) -> Vec<f32> {
    audio
        .chunks(SAMPLE_RATE / 100)
        .map(|c| 10.0 * (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32 + 1e-12).log10())
        .collect()
}

/// Shorten long, truly silent pauses (reading, thinking) before transcription.
///
/// Deliberately conservative: only runs of >= `SILENCE_MIN_S` in which *every*
/// 10 ms frame is near the noise floor are shortened, and `SILENCE_KEEP_S` of
/// silence is left on both sides. Any sound inside a pause (whisper, a single
/// syllable) breaks the run, so nothing audible is removed. Recordings without
/// a clear gap between floor and speech are returned unchanged.
pub fn compress_silence(audio: &[f32]) -> Vec<f32> {
    let fr = SAMPLE_RATE / 100;
    let db = frame_db(audio);
    if db.len() < 2 * (SILENCE_MIN_S * 100.0) as usize {
        return audio.to_vec();
    }
    let mut sorted = db.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f32| sorted[((sorted.len() - 1) as f32 * p) as usize];
    let (floor, speech) = (pct(0.10), pct(0.90));
    let thr = (floor + SILENCE_ABOVE_FLOOR_DB).min(speech - SILENCE_BELOW_SPEECH_DB);
    if thr <= floor {
        return audio.to_vec();
    }

    let min_frames = (SILENCE_MIN_S * 100.0) as usize;
    let keep = samples(SILENCE_KEEP_S);
    let mut out = Vec::with_capacity(audio.len());
    let mut copied = 0; // samples of `audio` handled so far
    let mut i = 0;
    while i < db.len() {
        if db[i] > thr {
            i += 1;
            continue;
        }
        let j = (i..db.len()).find(|&k| db[k] > thr).unwrap_or(db.len());
        if j - i >= min_frames {
            let (s, e) = (i * fr, (j * fr).min(audio.len()));
            out.extend_from_slice(&audio[copied..s + keep]);
            copied = e - keep;
        }
        i = j;
    }
    out.extend_from_slice(&audio[copied..]);
    out
}

fn voiced_secs(mask: &[bool], t0: f32, t1: f32) -> f32 {
    let i0 = ((t0.max(0.0)) * 100.0) as usize;
    let i1 = ((t1.max(0.0) * 100.0) as usize).min(mask.len());
    if i1 <= i0 {
        0.0
    } else {
        mask[i0..i1].iter().filter(|&&v| v).count() as f32 / 100.0
    }
}

/// Transcribe `audio` (16 kHz mono) with Parakeet. `recognize` runs the model on
/// a slice and returns its words with start times *relative to that slice*.
pub fn transcribe<F>(audio: &[f32], mut recognize: F) -> Result<String>
where
    F: FnMut(&[f32]) -> Result<Vec<TimedWord>>,
{
    let words = transcribe_words(audio, &mut recognize)?;
    Ok(words
        .into_iter()
        .map(|w| w.text)
        .collect::<Vec<_>>()
        .join(" "))
}

pub fn transcribe_words<F>(audio: &[f32], recognize: &mut F) -> Result<Vec<TimedWord>>
where
    F: FnMut(&[f32]) -> Result<Vec<TimedWord>>,
{
    if audio.is_empty() {
        return Ok(vec![]);
    }
    let mut buf = audio.to_vec();
    buf.resize(audio.len() + samples(TAIL_PAD_S), 0.0);
    let n = buf.len();
    let (win, ov) = (samples(WINDOW_S), samples(OVERLAP_S));

    // ---- pass 1: overlapped windows, keep each word from its own window ----
    let ranges = window_ranges(n, win, ov);
    let total = ranges.len();
    let mut words: Vec<TimedWord> = Vec::new();
    for (idx, &(s, e)) in ranges.iter().enumerate() {
        if total > 1 {
            log::debug!(
                "Parakeet window {}/{} ({:.1}–{:.1}s of {:.1}s)",
                idx + 1,
                total,
                secs(s),
                secs(e),
                secs(audio.len())
            );
        }
        let lo = if s == 0 { f32::MIN } else { secs(s + ov / 2) };
        let hi = if e == n { f32::MAX } else { secs(e - ov / 2) };
        let ws = recognize(&buf[s..e]).map_err(|err| {
            anyhow::anyhow!(
                "Parakeet transcription failed on chunk {} ({:.0}–{:.0}s): {}",
                idx + 1,
                secs(s),
                secs(e),
                err
            )
        })?;
        for w in ws {
            let t = secs(s) + w.start;
            let text = w.text.trim();
            if t >= lo && t < hi && !text.is_empty() {
                words.push(TimedWord { start: t, text: text.to_string() });
            }
        }
    }

    // ---- pass 2: repair voiced spans with no recognised words ----
    let mask = voiced_mask(audio);
    let end_t = secs(audio.len());
    let mut i: isize = -1; // -1 = the span before the first word
    loop {
        let (cur, g0) = if i < 0 {
            (0.0, 0.0)
        } else {
            let c = words[i as usize].start;
            (c, c + WORD_SPAN_S)
        };
        let next = words.get((i + 1) as usize).map(|w| w.start).unwrap_or(end_t);
        let g1 = next - 0.15;
        let mut inserted = 0usize;
        if g1 - g0 > GAP_MIN_S && voiced_secs(&mask, g0, g1) >= GAP_MIN_VOICED_S {
            let s0 = if i < 0 { 0.0 } else { (cur - 0.3).max(0.0) };
            let s1 = (next + 0.3).min(end_t);
            for pad in REPAIR_PADS_S {
                let mut seg = audio[samples(s0)..samples(s1).min(audio.len())].to_vec();
                seg.resize(seg.len() + samples(pad), 0.0);
                let lo = if i < 0 { f32::MIN } else { cur + 0.25 };
                let new: Vec<TimedWord> = recognize(&seg)?
                    .into_iter()
                    .map(|w| TimedWord { start: s0 + w.start, text: w.text.trim().to_string() })
                    .filter(|w| !w.text.is_empty() && w.start >= lo && w.start < next - 0.1)
                    .collect();
                if !new.is_empty() {
                    log::debug!(
                        "Parakeet gap repair {:.2}–{:.2}s: recovered {} word(s)",
                        g0,
                        g1,
                        new.len()
                    );
                    inserted = new.len();
                    let at = (i + 1) as usize;
                    words.splice(at..at, new);
                    break;
                }
            }
        }
        i += 1 + inserted as isize;
        if i as usize >= words.len() {
            break;
        }
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = SAMPLE_RATE;

    #[test]
    fn ranges_cover_and_overlap() {
        let (win, ov) = (samples(WINDOW_S), samples(OVERLAP_S));
        assert_eq!(window_ranges(10 * SR, win, ov), vec![(0, 10 * SR)]);
        assert_eq!(window_ranges(win, win, ov), vec![(0, win)]);
        for len in (win + 1..win * 5).step_by(997) {
            let r = window_ranges(len, win, ov);
            assert_eq!(r[0].0, 0);
            assert_eq!(r.last().unwrap().1, len, "tail not covered for {len}");
            for p in r.windows(2) {
                assert_eq!(p[0].1 - p[1].0, ov, "overlap must be exact");
                assert!(p[1].1 > p[0].1, "window contained in predecessor");
            }
        }
    }

    /// Synthetic "speech": alternating 1 s voiced bursts / 0.2 s silence, with a
    /// fake recognizer that reports one word per burst (word = burst index).
    fn speech(secs_total: usize) -> Vec<f32> {
        let mut a = vec![0.0f32; secs_total * SR];
        for (i, x) in a.iter_mut().enumerate() {
            let t = i % (SR * 12 / 10);
            if t < SR {
                *x = 0.3 * ((i as f32) * 0.07).sin();
            } else {
                *x = 0.0005 * ((i as f32) * 1.3).sin();
            }
        }
        a
    }
    fn burst_words(slice: &[f32], offset_s: f32) -> Vec<TimedWord> {
        // a word starts wherever a burst starts inside the slice
        let mut out = vec![];
        let period = SR * 12 / 10;
        let off = samples(offset_s);
        for k in 0.. {
            let abs = k * period;
            if abs >= off + slice.len() {
                break;
            }
            if abs >= off && abs + SR / 2 <= off + slice.len() {
                out.push(TimedWord { start: secs(abs - off), text: format!("w{k}") });
            }
        }
        out
    }

    #[test]
    fn long_audio_has_no_duplicate_or_missing_words() {
        let a = speech(100);
        let mut calls = 0usize;
        // recognizer needs to know the slice offset: recover it by matching
        // against the padded buffer (windows are cut from it in order).
        let ranges = window_ranges(a.len() + samples(TAIL_PAD_S), samples(WINDOW_S), samples(OVERLAP_S));
        let out = transcribe_words(&a, &mut |slice: &[f32]| {
            let (s, _) = ranges[calls.min(ranges.len() - 1)];
            calls += 1;
            Ok(burst_words(slice, secs(s)))
        })
        .unwrap();
        let names: Vec<String> = out.iter().map(|w| w.text.clone()).collect();
        let expected: Vec<String> = (0..names.len()).map(|k| format!("w{k}")).collect();
        assert_eq!(names, expected, "every burst exactly once, in order");
        assert!(names.len() >= 82, "got {} words", names.len());
    }

    #[test]
    fn dropped_final_phrase_is_repaired() {
        // 10 s of speech; the model "forgets" everything after 6 s on the full
        // pass, but recognises it when given the shorter repair span.
        let a = speech(10);
        let full_len = a.len() + samples(TAIL_PAD_S);
        let out = transcribe(&a, |slice: &[f32]| {
            let mut w = if slice.len() == full_len {
                burst_words(slice, 0.0)
            } else {
                // repair span starts 0.3 s before the last kept word (w4 @ 4.8 s)
                burst_words(slice, 4.5)
            };
            if slice.len() == full_len {
                w.retain(|x| x.start < 6.0);
            }
            Ok(w)
        })
        .unwrap();
        assert!(out.ends_with("w7 w8"), "final words must be recovered, got: {out}");
        assert_eq!(out.matches("w4").count(), 1, "no duplicate of the anchor word: {out}");
    }

    #[test]
    fn retries_other_pads_when_repair_returns_nothing() {
        let a = speech(10);
        let full_len = a.len() + samples(TAIL_PAD_S);
        let mut repair_calls = 0;
        let out = transcribe(&a, |slice: &[f32]| {
            if slice.len() == full_len {
                return Ok(burst_words(slice, 0.0).into_iter().filter(|x| x.start < 6.0).collect());
            }
            repair_calls += 1;
            Ok(if repair_calls < 2 { vec![] } else { burst_words(slice, 4.5) })
        })
        .unwrap();
        assert!(repair_calls >= 2);
        assert!(out.ends_with("w8"), "got: {out}");
    }

    #[test]
    fn silence_never_triggers_repair() {
        let a = vec![0.0f32; 20 * SR];
        let mut calls = 0;
        let out = transcribe(&a, |_| {
            calls += 1;
            Ok(vec![])
        })
        .unwrap();
        assert_eq!(out, "");
        assert_eq!(calls, 1, "silent audio must not be re-transcribed");
    }

    #[test]
    fn short_audio_is_single_padded_window() {
        let a = speech(5);
        let mut lens = vec![];
        transcribe(&a, |s: &[f32]| {
            lens.push(s.len());
            Ok(burst_words(s, 0.0))
        })
        .unwrap();
        assert_eq!(lens, vec![a.len() + samples(TAIL_PAD_S)]);
    }

    #[test]
    fn propagates_errors_with_chunk_context() {
        let a = speech(60);
        let err = transcribe(&a, |_| Err(anyhow::anyhow!("boom"))).unwrap_err();
        assert!(err.to_string().contains("chunk 1"), "got: {err}");
    }

    fn tone(secs_: f32, amp: f32) -> Vec<f32> {
        (0..samples(secs_))
            .map(|i| amp * (i as f32 * 0.3).sin())
            .collect()
    }

    fn noise(secs_: f32, amp: f32) -> Vec<f32> {
        // Deterministic pseudo-noise floor.
        let mut x: u32 = 12345;
        (0..samples(secs_))
            .map(|_| {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                amp * ((x >> 16) as f32 / 32768.0 - 1.0)
            })
            .collect()
    }

    #[test]
    fn compress_silence_shortens_long_pause_only() {
        let mut a = tone(5.0, 0.1);
        a.extend(noise(6.0, 1e-4)); // long pause -> 0.8 s
        a.extend(tone(5.0, 0.1));
        a.extend(noise(1.0, 1e-4)); // short pause -> kept
        a.extend(tone(5.0, 0.1));
        let out = compress_silence(&a);
        let removed = secs(a.len() - out.len());
        assert!((removed - (6.0 - 2.0 * SILENCE_KEEP_S)).abs() < 0.05, "removed {removed}");
    }

    #[test]
    fn compress_silence_keeps_whisper_inside_pause() {
        let mut a = tone(5.0, 0.1);
        a.extend(noise(3.0, 1e-4));
        a.extend(tone(2.0, 0.003)); // whisper: ~30 dB below speech, far above floor
        a.extend(noise(3.0, 1e-4));
        a.extend(tone(5.0, 0.1));
        let out = compress_silence(&a);
        let removed = secs(a.len() - out.len());
        // Both 3 s pauses shortened, whisper untouched.
        assert!((removed - 2.0 * (3.0 - 2.0 * SILENCE_KEEP_S)).abs() < 0.05, "removed {removed}");
        let whisper_frames = frame_db(&out).iter().filter(|&&d| d > -60.0 && d < -45.0).count();
        assert!(whisper_frames >= 195, "whisper frames {whisper_frames}");
    }

    #[test]
    fn compress_silence_leaves_flat_audio_alone() {
        let a = noise(10.0, 0.01);
        assert_eq!(compress_silence(&a).len(), a.len());
        let b = tone(10.0, 0.1);
        assert_eq!(compress_silence(&b).len(), b.len());
    }

}
