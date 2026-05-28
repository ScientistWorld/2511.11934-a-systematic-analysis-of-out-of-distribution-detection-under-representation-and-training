import sys

from method.run_cifar10 import main


if __name__ == "__main__":
    if "--loss" in sys.argv:
        raise SystemExit("CE baseline wrapper fixes --loss=ce; pass other training options only")
    sys.argv = [sys.argv[0], "--loss", "ce", *sys.argv[1:]]
    main()
