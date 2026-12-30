# Sealed low-resolution lists

`test_sealed.json` (30 entries, 10 per bin 4.5-5.5 / 5.5-6.5 / 6.5-8.0 A, released from 2025-06-01, 30 % clusters
disjoint from every cluster of the shipped lists and of `split.json` train / val) is the held-out benchmark of the
low-resolution extension. Never tune on it: no checkpoint, threshold, augmentation, filter or arm is chosen by it; each
trained arm and the shipped weights are scored on it once, at the end. `val_sealed.json` (14 entries, 2024) chooses
checkpoints. The SHA-256 of both lists is in `rule.json` (of `json.dumps(list, sort_keys=True)`, the list under `test` / `val`; not of
the file's bytes; tests/test_training_structor.py checks it and that no training list holds a sealed entry); a changed
list means a new, named split, not an edit.
