# Reproducing results and inspecting sources

## Gaussian Splatting track

The [solutions index](../solutions/README.md) links all 88 scores to the corresponding source changes. To recover the files for a single nomination, run the command in its README from the RSI-3D repository root. The equivalent command from `bench/tracks/gaussian-splatting/` works as well.

The advanced examples below run from `bench/history/gaussian-splatting/`. Each task–agent pair has a recorded Dev edition and a frozen source digest.

## Reconstructing the three trees

```sh
python3 -m rsi3d verify --sources
python3 -m rsi3d list
python3 -m rsi3d checkout fastgs-training gpt-6.3-astra original --variant baseline
python3 -m rsi3d checkout fastgs-training gpt-6.3-astra effective
python3 -m rsi3d checkout fastgs-training gpt-6.3-astra submission --variant submitted
```

- **Baseline** contains the immutable starting versions of the files used to calculate the source digest. Read-only infrastructure outside that digest is excluded.
- **Effective** applies each new or modified file under `changes/` to the baseline. It reconstructs the version hash of the evaluated editable code. Use it to review an implementation.
- **Submitted** restores the exact submitted file set. The 16 submissions with omitted baseline files list them under `inherited_only` in their layout. The original runner inherits those files when it stages the submission. Use this variant with a matching evaluator.
- The optional `--variant changes` exports only added or edited files.

To compare the first two trees, use `git diff --no-index --stat original effective`. Git returns status 1 when it finds differences. Checkout always requires a fresh output path. It only copies source files.

## Integrity

In the original runner, file paths are relative POSIX paths sorted by path components. For each included file the revision hash consumes the UTF-8 relative path, a zero byte, the ASCII SHA-256 hex digest of the original bytes and another zero byte. The resulting SHA-256 must equal the revision attached to all three seed records. Preserve line endings. The two SHA256SUMS files here independently cover the recorded results and the solutions. Digests detect changes with respect to the supplied manifests. They do not authenticate the publisher.

## Execution boundary

Offline verification and checkout do not execute submitted code. To run a new experiment, first follow the [GPU setup guide](../../../docs/gaussian-splatting/RUN.md). From `bench/history/gaussian-splatting/`, the following command uses the submitted overlay created above.

```sh
../../rsi evaluate fastgs-training --split dev --repo ./submission --gpu 0
```

Use [offline analysis](../README.md) to reproduce the published scores from the recorded hidden measurements. The original hidden scenes remain private.

## Attribution and release review

The archive preserves available upstream notices under `solutions/notices/` and existing source headers. Notices are grouped by task, with the two tttLRM tasks sharing a folder. The archive does not assign a new license to third-party implementations. Review the upstream terms and the provenance of modifications before distributing source code. Keep historical solutions outside the development environment of future evaluation runs.


## Research distribution

This edition keeps the original measurements and revision identifiers. The [notice map](../notice-map.json) records pairs of original and distributed file hashes. The distribution adds one modification comment to marked FreeTimeGS++ files and restores the ten-line Inria notice, followed by a blank line, to [six FastGS and Scaffold-GS files](../../../../NOTICE.md#historical-attribution).

Archive verification recognizes only an exact registered file digest. It validates the corresponding prefix and checks the remaining bytes against the recorded original digest in memory. All checkout variants keep the notices on disk. Live evaluations hash the complete distributed files, so their revision IDs may differ from the historical IDs. Retain the relevant [component licenses](../solutions/notices/) and notices with any permitted exports.
