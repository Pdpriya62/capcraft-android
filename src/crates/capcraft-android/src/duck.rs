// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! Lower under speech: a sound turned down while somebody talks in the other
//! clips, and back up between.
//!
//! The voice detector that times the captions finds the talk. The sound then
//! gets volume keys, which can be moved or taken off like any others: a short
//! way down before the talk, a slower way up after it, and no way up at all
//! in a gap too short to be worth it.

use concat_media::{AudioDecoder, AudioOptions, SampleFormat};
use concat_project::commands::Command;
use concat_project::model::{ClipKind, KeyProperty};
use concat_speech::transcribe::speech_in;

use crate::session::{MobileSession, TimelineView};
use crate::{MobileError, context};

/// How loud the sound is under speech, against its own volume: 12 dB down.
const UNDER: f64 = 0.25;
/// How long it takes down before the talk, and up after it, seconds.
const DOWN: f64 = 0.25;
const UP: f64 = 0.5;
/// A gap between two stretches of talk shorter than this stays down.
const GAP: f64 = 1.5;

/// The keys, as (seconds into the sound, volume), that hold a sound
/// `length` seconds long at `volume`, but lower during `speech`: spans in
/// seconds into the sound, in any order.
fn keys(mut speech: Vec<(f64, f64)>, length: f64, volume: f64) -> Vec<(f64, f64)> {
    speech.retain(|&(from, to)| to > 0.0 && from < length && to > from);
    speech.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut talk: Vec<(f64, f64)> = Vec::new();
    for (from, to) in speech {
        match talk.last_mut() {
            Some(last) if from - last.1 < GAP => last.1 = last.1.max(to),
            _ => talk.push((from, to)),
        }
    }
    let low = volume * UNDER;
    let mut keys = Vec::new();
    for (from, to) in talk {
        // talk at the very start or end has no way down or up to it
        if from - DOWN > 0.0 {
            keys.push((from - DOWN, volume));
        }
        keys.push((from.max(0.0), low));
        keys.push((to.min(length), low));
        if to + UP < length {
            keys.push((to + UP, volume));
        }
    }
    keys
}

#[uniffi::export]
impl MobileSession {
    /// Turns the sound `clip_id` down while there is speech in the other
    /// clips (`on`), or takes its volume keys off (`on` false). One undo
    /// step. Volume keys it already had are replaced. Errs when nobody
    /// talks during it.
    pub fn lower_under_speech(
        &self,
        clip_id: String,
        on: bool,
    ) -> Result<TimelineView, MobileError> {
        let mut commands = vec![Command::ClearClipKeys {
            clip_id: clip_id.clone(),
            property: KeyProperty::Volume,
        }];
        if !on {
            return self.run(commands);
        }
        // the sound's place, and the stretch of each other clip that plays during it
        let (length, volume, others) = self.with_session(|session| {
            let project = session.project();
            let clips = &project.active().clips;
            let sound = clips
                .iter()
                .find(|clip| clip.id == clip_id)
                .ok_or_else(|| MobileError::Failed("That clip is gone.".to_owned()))?;
            let end = sound.start + sound.duration;
            let others: Vec<_> = clips
                .iter()
                .filter(|clip| {
                    clip.id != clip_id
                        && clip.muted != Some(true)
                        && matches!(clip.kind, ClipKind::Audio | ClipKind::Video)
                })
                .filter_map(|clip| {
                    let media = project.media.iter().find(|item| item.id == clip.media_id)?;
                    let from = clip.start.max(sound.start);
                    let to = (clip.start + clip.duration).min(end);
                    (media.has_audio && to - from > 0.1).then(|| {
                        let speed = clip.speed.max(1e-6);
                        (
                            media.path.clone(),
                            clip.audio_stream.map(|index| index as usize),
                            from - sound.start,
                            speed,
                            clip.source_start + (from - clip.start) * speed,
                            (to - from) * speed,
                        )
                    })
                })
                .collect();
            Ok((sound.duration, sound.volume, others))
        })?;
        let dirs = &context()?.dirs;
        let mut speech = Vec::new();
        for (path, stream, at, speed, from, span) in others {
            let mut decoder = AudioDecoder::open(
                &path,
                &AudioOptions {
                    start: Some(from),
                    duration: Some(span),
                    filters: Vec::new(),
                    rate: 16_000,
                    channels: 1,
                    format: SampleFormat::F32,
                    stream,
                },
            )
            .map_err(|error| MobileError::Failed(error.to_string()))?;
            let samples = decoder
                .collect_f32()
                .map_err(|error| MobileError::Failed(error.to_string()))?;
            speech.extend(
                speech_in(dirs, &samples)
                    .into_iter()
                    .map(|(a, b)| (at + a / speed, at + b / speed)),
            );
        }
        let keys = keys(speech, length, volume);
        if keys.is_empty() {
            return Err(MobileError::Failed(
                "Nobody talks during this sound.".to_owned(),
            ));
        }
        commands.extend(keys.into_iter().map(|(at, value)| Command::SetClipKey {
            clip_id: clip_id.clone(),
            property: KeyProperty::Volume,
            at: (at / length).clamp(0.0, 1.0),
            value,
            ease: Default::default(),
        }));
        self.run(commands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sound_goes_down_for_talk_and_comes_back() {
        assert_eq!(
            keys(vec![(2.0, 4.0)], 10.0, 0.8),
            [(1.75, 0.8), (2.0, 0.2), (4.0, 0.2), (4.5, 0.8)]
        );
    }

    #[test]
    fn it_stays_down_through_a_short_gap_and_not_a_long_one() {
        let short = keys(vec![(5.0, 6.0), (2.0, 4.0)], 10.0, 1.0);
        assert_eq!(short, [(1.75, 1.0), (2.0, 0.25), (6.0, 0.25), (6.5, 1.0)]);
        let long = keys(vec![(2.0, 4.0), (6.0, 7.0)], 10.0, 1.0);
        assert_eq!(long.len(), 8);
        assert!(
            long.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "{long:?}"
        );
    }

    #[test]
    fn talk_over_either_end_leaves_it_down_there() {
        assert_eq!(
            keys(vec![(-1.0, 20.0)], 10.0, 1.0),
            [(0.0, 0.25), (10.0, 0.25)]
        );
        assert!(keys(vec![(11.0, 12.0), (-3.0, -1.0)], 10.0, 1.0).is_empty());
        assert!(keys(Vec::new(), 10.0, 1.0).is_empty());
    }
}
