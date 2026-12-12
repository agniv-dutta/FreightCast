from __future__ import annotations

def main() -> None:
    from .cv_train import run_cv_and_train_final

    print(run_cv_and_train_final())


if __name__ == "__main__":
    main()
