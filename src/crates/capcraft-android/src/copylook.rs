// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! Copy look: how one picture looks, put on others. Its filters, colour and
//! effects, its opacity, its blend mode and its mask go across, with the
//! keys on the last three. Where a clip sits, how it is cropped, its speed
//! and its sound are its own and stay.

use concat_project::commands::Command;
use concat_project::model::{AppliedFilter, Clip, ClipKind, KeyProperty};
use serde_json::json;

use crate::MobileError;
use crate::session::{MobileSession, TimelineView};

/// The crop page's turn. It rides in the effect chain but is part of the
/// crop, which belongs to the picture it was set on.
const STRAIGHTEN: &str = "capcraft.straighten";

/// The keys that are part of a look.
const KEYED: [KeyProperty; 8] = [
    KeyProperty::Opacity,
    KeyProperty::MaskX,
    KeyProperty::MaskY,
    KeyProperty::MaskWidth,
    KeyProperty::MaskHeight,
    KeyProperty::MaskRotation,
    KeyProperty::MaskRoundness,
    KeyProperty::MaskFeather,
];

/// Whether `clip` is a picture: something with a look of its own to copy.
fn is_picture(clip: &Clip) -> bool {
    matches!(clip.kind, ClipKind::Video | ClipKind::Image)
}

/// `to`'s effect chain once it looks like `from`: `to`'s own straightening,
/// which goes first, then everything on `from` but its straightening.
fn chain(from: &Clip, to: &Clip) -> Vec<AppliedFilter> {
    let turn = to.video_effects.iter().filter(|it| it.id == STRAIGHTEN);
    let look = from.video_effects.iter().filter(|it| it.id != STRAIGHTEN);
    turn.chain(look).cloned().collect()
}

/// The commands that make `to` look like `from`.
fn commands(from: &Clip, to: &Clip) -> Result<Vec<Command>, MobileError> {
    let patch = json!({
        "op": "updateClip",
        "clipId": to.id,
        "patch": {
            "videoEffects": chain(from, to),
            "opacity": from.opacity,
            "blend": from.blend,
            "mask": from.mask,
        },
    });
    let mut commands = vec![
        serde_json::from_value(patch).map_err(|error| MobileError::Failed(error.to_string()))?,
    ];
    commands.extend(KEYED.map(|property| Command::ClearClipKeys {
        clip_id: to.id.clone(),
        property,
    }));
    commands.extend(
        from.keys
            .iter()
            .filter(|key| KEYED.contains(&key.property))
            .map(|key| Command::SetClipKey {
                clip_id: to.id.clone(),
                property: key.property,
                at: key.at,
                value: key.value,
                ease: key.ease,
            }),
    );
    Ok(commands)
}

#[uniffi::export]
impl MobileSession {
    /// Makes every picture among `to` look like the clip `from`, as one
    /// undo step. Errs when `from` is gone or there is nothing to change.
    pub fn paste_look(&self, from: String, to: Vec<String>) -> Result<TimelineView, MobileError> {
        let timeline = self.timeline();
        let from = timeline
            .clips
            .iter()
            .find(|clip| clip.id == from && is_picture(clip))
            .ok_or_else(|| "The clip the look was copied from is gone.".to_owned())?;
        let mut all = Vec::new();
        for clip in &timeline.clips {
            if clip.id != from.id && is_picture(clip) && to.contains(&clip.id) {
                all.extend(commands(from, clip)?);
            }
        }
        if all.is_empty() {
            return Err("There is no other clip to put the look on."
                .to_owned()
                .into());
        }
        self.run(all)
    }
}
