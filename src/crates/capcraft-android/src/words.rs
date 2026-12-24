// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! The transcript word by word: gathered into lines, its hesitations found,
//! and words cut out of the main track, all that are picked in one undo step.

use crate::pauses::moved;
use crate::session::{MobileSession, TimelineView};
use crate::speech::{TranscriptLine, TranscriptWord};
use crate::{MobileError, seconds};

/// A quiet this long between two words starts a new line, microseconds.
const LINE_GAP_US: i64 = 700_000;
/// The most words a line holds when nothing else ends it.
const LINE_WORDS: usize = 14;

/// Whether `word` is a hesitation: "um", "uh", "er", "hm" and the like,
/// however drawn out. Only sounds nobody means to say: "like" and "so" are
/// words, and stay for the user to pick.
pub(crate) fn is_filler(word: &str) -> bool {
    let mut letters: Vec<char> = word
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(char::to_lowercase)
        .collect();
    letters.dedup();
    let sound: String = letters.into_iter().collect();
    matches!(
        sound.as_str(),
        "um" | "uhm" | "uh" | "er" | "erm" | "hm" | "hum"
    )
}

fn text_of(words: &[TranscriptWord]) -> String {
    let texts: Vec<&str> = words.iter().map(|word| word.text.as_str()).collect();
    texts.join(" ")
}

/// `words`, in time order, as lines: one ends with its sentence, at a quiet,
/// or when it is long.
pub(crate) fn lines(words: Vec<TranscriptWord>) -> Vec<TranscriptLine> {
    let mut lines: Vec<Vec<TranscriptWord>> = Vec::new();
    for word in words {
        let new = lines
            .last()
            .and_then(|line| line.last().map(|last| (line.len(), last)));
        let new = new.is_none_or(|(count, last)| {
            count >= LINE_WORDS
                || last.text.ends_with(['.', '?', '!', '\u{0964}'])
                || word.start_us - last.end_us >= LINE_GAP_US
        });
        match lines.last_mut() {
            Some(line) if !new => line.push(word),
            _ => lines.push(vec![word]),
        }
    }
    lines
        .into_iter()
        .filter_map(|words| {
            Some(TranscriptLine {
                start_us: words.first()?.start_us,
                end_us: words.last()?.end_us,
                text: text_of(&words),
                words,
            })
        })
        .collect()
}

/// `lines` without the words that `cut` holds, and without a line that has
/// none left.
fn without(lines: Vec<TranscriptLine>, cut: &[TranscriptWord]) -> Vec<TranscriptLine> {
    lines
        .into_iter()
        .filter_map(|mut line| {
            line.words.retain(|word| !cut.contains(word));
            line.text = text_of(&line.words);
            (!line.words.is_empty()).then_some(line)
        })
        .collect()
}

/// What cutting words leaves: the timeline, and the transcript moved to
/// match it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct WordsCut {
    /// The timeline without them.
    pub view: TimelineView,
    /// The transcript without them, each line where it now sits.
    pub lines: Vec<TranscriptLine>,
}

#[uniffi::export]
impl MobileSession {
    /// Cuts `words`, some of those in `lines`, out of the main track as one
    /// undo step, and moves the transcript to match.
    pub fn cut_words(
        &self,
        words: Vec<TranscriptWord>,
        lines: Vec<TranscriptLine>,
    ) -> Result<WordsCut, MobileError> {
        // words that touch go as one cut, so no sliver is left between them
        let mut spans: Vec<(i64, i64)> = words.iter().map(|w| (w.start_us, w.end_us)).collect();
        spans.sort_unstable();
        let mut cuts: Vec<(i64, i64)> = Vec::new();
        for (start, end) in spans {
            match cuts.last_mut() {
                Some(last) if start <= last.1 + 1_000 => last.1 = last.1.max(end),
                _ => cuts.push((start, end)),
            }
        }
        let cuts: Vec<(f64, f64)> = cuts
            .into_iter()
            .map(|(start, end)| (seconds(start), seconds(end)))
            .collect();
        let view = self.cut_ranges(&cuts)?;
        Ok(WordsCut {
            view,
            lines: moved(without(lines, &words), &cuts),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start: i64, end: i64, text: &str) -> TranscriptWord {
        TranscriptWord {
            start_us: start * 1000,
            end_us: end * 1000,
            text: text.to_owned(),
            filler: is_filler(text),
        }
    }

    #[test]
    fn hesitations_are_told_from_words() {
        for text in [
            "um,", "Um", "Ummm...", "uh", "Uhhh,", "uhm", "er", "erm", "Hmm.",
        ] {
            assert!(is_filler(text), "{text}");
        }
        for text in [
            "umbrella", "so", "like", "her", "a", "uh-huh", "mhm", "", "हम",
        ] {
            assert!(!is_filler(text), "{text}");
        }
    }

    #[test]
    fn words_gather_into_lines() {
        let all = lines(vec![
            word(0, 300, "It"),
            word(300, 600, "works."),
            word(600, 900, "Then"),
            word(1700, 2000, "stop"),
        ]);
        let texts: Vec<&str> = all.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(texts, ["It works.", "Then", "stop"]);
        assert_eq!((all[0].start_us, all[0].end_us), (0, 600_000));
        let long = lines(
            (0..30)
                .map(|i| word(i * 100, i * 100 + 100, "la"))
                .collect(),
        );
        assert_eq!(long.len(), 3);
    }

    #[test]
    fn cut_words_leave_the_text_and_the_rest_moves_up() {
        let all = lines(vec![
            word(0, 300, "So,"),
            word(300, 800, "um,"),
            word(800, 1100, "hello."),
            word(1100, 1500, "Uh."),
            word(1500, 1900, "Bye."),
        ]);
        let gone: Vec<TranscriptWord> = all
            .iter()
            .flat_map(|line| line.words.iter().filter(|word| word.filler).cloned())
            .collect();
        assert_eq!(gone.len(), 2);
        let left = moved(without(all, &gone), &[(0.3, 0.8), (1.1, 1.5)]);
        let texts: Vec<&str> = left.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(texts, ["So, hello.", "Bye."]);
        assert_eq!((left[0].start_us, left[0].end_us), (0, 600_000));
        assert_eq!(left[0].words[1].start_us, 300_000);
        assert_eq!((left[1].start_us, left[1].end_us), (600_000, 1_000_000));
    }
}
