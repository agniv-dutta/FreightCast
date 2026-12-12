# Known limits and justified verification exception

## R1: clean-clone `make all` reproduction is blocked

R1 remains a documented exception and is not claimed as complete. The repository does not track its training and validation CSV inputs. `git ls-files data/raw` reports only `data/raw/.gitkeep`; the root `train-test.csv` and `validation.csv` files are ignored CSV inputs. A clean Git archive therefore has no training data.

Exact command error from running `make verify` in PowerShell:

```text
make : The term 'make' is not recognized as the name of a cmdlet, function, script file, or operable program. Check
the spelling of the name, or if a path was included, verify that the path is correct and try again.
FullyQualifiedErrorId : CommandNotFoundException
```

Exact R1 output from the direct verifier run:

```text
FAIL: R1 - missing file: docs\clean_clone_make_all.log
```

I extracted `HEAD` with `git archive`, set `PYTHONPATH` to that clone's `src`, and imported its training config to confirm the missing-input failure. Exact exception:

```text
FileNotFoundError: None of the candidate files found in C:\Users\Agniv Dutta\AppData\Local\Temp\freightcast-r1-465e866caedc485bae5930b7a3d963b2\data\raw: train_test.csv, train-test.csv
```

The clean-clone `make all` run cannot train or produce comparable output hashes without those ignored CSV inputs. GNU Make is also absent. The Makefile's verification recipe was executed directly as `.venv\Scripts\python scripts/verify_deliverables.py`. R1 is the one justified verification exception.

## Other environment observations

- Docker Compose could not connect to the daemon: `failed to connect to the docker API at npipe:////./pipe/docker_engine; check if the path is correct and if the daemon is running: open //./pipe/docker_engine: The system cannot find the file specified.` Local SQLite MLflow tracking and registry evidence was generated without Docker.
- `winget search --name "GNU Make" --source winget` failed because Windows could not access `winget.exe`; no `make.exe`, `nmake.exe`, or `mingw32-make.exe` was present in the checked paths.
