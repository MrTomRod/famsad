.PHONY: all daemon rust python test clean

all: daemon rust

daemon:
	cmake -S daemon -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

rust:
	cargo build --release --manifest-path Cargo.toml

test: daemon
	cargo test --manifest-path Cargo.toml
	python3 -m unittest discover -s tests -v

clean:
	rm -rf build bin target
