# Build status

Implemented 2026-11-01 (America/Los_Angeles).

Site identity is persisted in `.openai/hosting.json`: appgprj_6ae81315b260819189c63af633f37a9c. It is registered, private and not yet published. Expected origin is https://ecs174a-manga-lab.c171017.chatgpt.site (not a verified live link).

Completed: full UI, smooth perspective canvas controls and layer selection, immutable architecture/run snapshots in D1, current-version pointer, R2 image upload/read, JSON import/export, clone-to-new-version editor, version comparison, measured-metric and result views, producer CLI and integration guide. No real training runs or dataset inventory exist; seed only cnn-3-v1 in production.

Validation passed: TypeScript; final production build; local page/guide HTTP; architecture/run conflict rejection; related run revisions; invalid references and cycle rejection; atomic invalid-import rejection; current pointer; image upload/read and invalid format rejection. A separate local preview restart retained all records, digests, timestamps and images. `scripts/verify_api.py` writes explicitly labelled synthetic records ONLY to localhost; local runtime databases and outputs are ignored and must never be uploaded as experiment data.

Browser QA could not run: cua reports local browser use disabled in Work settings. Visual appearance/control feel has not been observed.

Direct user approval to publish the private Site was received after the original automatic review block. Publication is now proceeding with the existing Site ID and private audience. No training source credential is connected and no schedule exists. Owner-private access is essential to the current shared API authorization design.
