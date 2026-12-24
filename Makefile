# Development build: compiles the extension and places it next to the package.
.PHONY: all test clean
all: build/build.ninja
	ninja -C build
	cp build/_core*.so gradframe/
build/build.ninja:
	meson setup build
test: all
	python -m pytest tests -q
clean:
	rm -rf build gradframe/_core*
