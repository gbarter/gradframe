project('gradframe', 'cpp', version: '0.1.0.dev0', license: 'Apache-2.0',
  meson_version: '>=1.3',
  default_options: ['cpp_std=c++17', 'buildtype=release', 'b_ndebug=if-release'])

cpp = meson.get_compiler('cpp')
py = import('python').find_installation(pure: false)

eigen = declare_dependency(include_directories: include_directories('third_party/eigen-5.0.1', is_system: true),
  compile_args: ['-DEIGEN_MPL2_ONLY'])

# large template instantiations exceed the default section limit of Visual C++
big = cpp.get_id() in ['msvc', 'clang-cl'] ? ['/bigobj'] : []

core = static_library('gradframe_core', 'src/model.cpp', dependencies: eigen, cpp_args: big, pic: true,
  gnu_symbol_visibility: 'inlineshidden')

# nanobind's own sources are compiled directly so the build needs neither CMake nor a network.
nb = run_command(py, '-c', 'import nanobind as n; print(n.source_dir()); print(n.include_dir())',
  check: true).stdout().strip().split('\n')
nb_src = nb[0].strip()
nb_inc = include_directories(nb[1].strip(), nb_src / '../ext/robin_map/include', is_system: true)
# hidden symbols: without this, two nanobind extensions in one process share part of nanobind's static data on Linux and crash
nb_lib = static_library('nanobind', nb_src / 'nb_combined.cpp', include_directories: nb_inc, pic: true,
  dependencies: py.dependency(), override_options: ['warning_level=0'], gnu_symbol_visibility: 'inlineshidden',
  cpp_args: big + ['-DNB_COMPACT_ASSERTIONS'] + cpp.get_supported_arguments('-fno-strict-aliasing'))

py.extension_module('_core', 'src/bindings.cpp', link_with: [core, nb_lib],
  dependencies: [eigen, py.dependency()], include_directories: nb_inc, cpp_args: big,
  subdir: 'gradframe', install: true)
py.install_sources('gradframe/__init__.py', 'gradframe/bmodes.py', 'gradframe/frame.py', 'gradframe/modes.py',
  'gradframe/omdao.py', 'gradframe/sections.py', subdir: 'gradframe')
