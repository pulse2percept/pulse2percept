# simple makefile to simplify repetitive build env management tasks under posix

PIP ?= pip3
PYTHON ?= python3
PYTEST ?= pytest
FLAKE ?= flake8
UV ?= uv

all: install

clean:
	$(PYTHON) setup.py clean
	rm -rf build

distclean: clean
	rm -rf dist

install:
	$(PIP) install -e .

uninstall:
	$(PIP) uninstall pulse2percept -y

doc: install
	$(MAKE) -C doc html

tests: install
	$(PYTEST) --doctest-modules --showlocals -v pulse2percept

bench: install
	$(PIP) install -e ".[benchmark]"
	$(PYTEST) benchmarks --benchmark-only

flake:
	$(FLAKE) --ignore N802,N806,W504 --select W503,W605 `find . -name \*.py | grep -v setup.py | grep -v __init__.py | grep -v /doc/`

# Pins in the existing lock files are kept; `make lock UPGRADE=--upgrade`
# moves them to the latest versions:
lock:
	for name in ci ci-torch-min sdist-build; do \
		$(UV) pip compile $(UPGRADE) --universal --python-version 3.11 \
			--generate-hashes --torch-backend cpu \
			--no-emit-package pulse2percept \
			--custom-compile-command "make lock" \
			.github/requirements/$$name.in \
			-o .github/requirements/$$name.txt --quiet || exit 1; \
	done

help:
	@ echo 
	@ echo "pulse2percept Makefile options:"
	@ echo 
	@ echo "make               Installs pulse2percept"
	@ echo "make uninstall     Uninstalls pulse2percept"       
	@ echo "make tests         Installs pulse2percept and runs the test suite"
	@ echo "make bench         Installs pulse2percept and runs the benchmark suite"
	@ echo "make doc           Installs pulse2percept and generates the documentation"
	@ echo "make lock          Regenerates the CI lock files (requires uv)"
	@ echo "make clean         Cleans out all build files"
	@ echo "make distclean     Cleans out all build and dist files"
	@ echo "make help          Brings up this message"
