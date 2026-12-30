# DogCam

Watches two home cameras for my dog and tells me what she is up to: naps, trips outside, and anything worrying. I build it with Claude.

- **Local detection:** YOLO finds the dog and CLIP picks the best photo, all on my own machine.
- **Few alerts:** it only speaks up when something changes.
- **Privacy first:** every picture is checked for people before it is shared, and any doubt means no picture.
- **Second opinion:** Claude looks at doubtful person alerts to weed out false ones.
- **Moving camera:** patrols the room and follows her (`ptzctl.py`).

Camera addresses, logins and alert channels live in a private `config.json` that is not included, and there is no footage here. The history was rebuilt from dated saved versions, from before this project used git.
