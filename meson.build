project('gradframe', 'cpp', version: '0.1.0.dev0', license: 'Apache-2.0',
  meson_version: '>=1.3',
  default_options: ['cpp_std=c++17', 'buildtype=release', 'b_ndebug=if-release'])

py = import('python').find_installation(pure: false)
nb_dir = run_command(py, '-c',
  'import nanobind, os; print(os.path.dirname(nanobind.__file__))', check: true).stdout().strip()

eigen = declare_dependency(include_directories: include_directories('third_party/eigen-5.0.1', is_system: true),
  compile_args: ['-DEIGEN_MPL2_ONLY'])

core = static_library('gradframe_core', 'src/model.cpp', dependencies: eigen, pic: true)

# nanobind's own sources are compiled directly so the build needs no network.
nb_lib = static_library('nanobind', nb_dir / 'src' / 'nb_combined.cpp', pic: true,
  dependencies: py.dependency(), override_options: ['warning_level=0'],
  cpp_args: ['-DNB_COMPACT_ASSERTIONS', '-fno-strict-aliasing',
    '-I' + nb_dir / 'include', '-I' + nb_dir / 'ext/robin_map/include'])

py.extension_module('_core', 'src/bindings.cpp', link_with: [core, nb_lib],
  dependencies: [eigen, py.dependency()],
  cpp_args: ['-isystem' + nb_dir / 'include'],
  subdir: 'gradframe', install: true)
py.install_sources(['gradframe/__init__.py', 'gradframe/frame.py', 'gradframe/modes.py', 'gradframe/omdao.py', 'gradframe/sections.py', 'gradframe/bmodes.py'], subdir: 'gradframe')
