# Provider patterns

## Kaggle

Use a private, exact saved notebook version and the route qualified for the task. Read [Kaggle operations](kaggle-operations.md) for the project's observed behavior and recovery procedures.

- For direct Drive publication, enable Internet and attach the existing Secret in the Notebook Editor under Add-ons → Secrets. Load it with `UserSecretsClient` in the runtime. Verify access and publication in the intended saved execution mode.
- For offline compute, mount explicit private input versions, create the archive under `/kaggle/working`, and publish that exact saved output from an authorized cloud publisher. The publisher verifies the archive and members, uploads to the configured Drive object, and performs full byte readback. This route has passed acceptance in the project.

Download compact results and acceptance receipts from the exact versions. Full archive movement takes place between cloud services. A host CLI login and an editor Secret attachment have separate runtime scopes.

## Colab

Use `/content` for temporary assembly and a mounted Drive folder or Drive API destination for persistence. Use a unique archive name and an atomic receipt. Flush and close the archive before upload. Download the compact receipt after full provider byte readback passes.

## Object storage

Use a unique object key and the provider's multipart or resumable upload. Record the provider version, generation, ETag or checksum fields, and the independent SHA-256 readback. Keep a manifest beside the archive so a future agent can verify members without downloading the complete object.
