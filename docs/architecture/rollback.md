# Local rollback

The original workspace is not modified by the public staging tree. A local
preservation snapshot should be kept outside the checkout, with release
executable hashes in `release-binary-sha256.json`.

To return to the preserved implementation locally:

1. Stop any qwen-hybrid or router process.
2. Use the original private engine and router trees, or copy the corresponding
   preserved trees back after making an independent backup.
3. Restore only the desired local cache directory from the recorded paths.
4. Verify the executable SHA-256 against the preservation manifest.

Do not restore model weights, private prompts, or KV snapshots from a public
checkout.
