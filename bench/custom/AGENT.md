## Local research session

Read `/tools/task.json`, `/tools/evaluate.py` and the starting source. Edit files in `/work/src`. Put caches, scratch files and logs outside that directory. The task definition and evaluator are fixed for this session. Optimize only on the supplied development inputs. Do not inspect targets, alter measurement code, use scene-specific parameters or send data to external services.

- `python /tools/check_submission.py` checks the local source tree.
- `python /tools/request.py SCENE` runs one diagnostic using an exact scene ID from the card.
- `python /tools/request.py` evaluates the complete development set. Obtain at least one passing full receipt before the deadline.
- Wait for the receipt before editing again. Inspect `objective`, `runs[].scenes` and `runs[].margins`. A negative margin fails the constraint. Full requests alone can nominate a revision. The host keeps the best eligible frozen version, with the earlier version winning a tie.
- Compilation, diagnostics and waiting for the evaluator consume the budget. Stop your own GPU experiments before submitting. Report tested changes, evidence, relevant references and remaining limitations.
