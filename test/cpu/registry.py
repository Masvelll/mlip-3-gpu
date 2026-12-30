"""Check incremental registry builds without compiling SIMD instructions."""
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as work:
        d = Path(work).resolve()
        (d / 'src').symlink_to(root / 'src', target_is_directory=True)
        (d / 'make').mkdir()
        (d / 'make/config.mk').touch()
        (d / 'Makefile').write_text('OBJ_DIR := obj\nCPU_MODELS := models more\ninclude src/cpu/rules.mk\n')
        target = Path('obj/cpu/registry.mk')

        def build(expect=True):
            result = subprocess.run(['make', '-j2', str(target)], cwd=d, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=30)
            assert (result.returncode == 0) == expect, result.stdout
            return (d / target).read_text().splitlines()

        model = d / 'al.mtp'
        manifest, more = d / 'models', d / 'more'
        shutil.copyfile(root / 'test/examples/03.calculate_efs/pot.almtp', model)
        text = model.read_bytes()
        two = d / 'al2.mtp'
        two.write_bytes(text.replace(b'species_count = 1', b'species_count = 2', 1))
        assert two.read_bytes() != text
        manifest.write_text('# Duplicate graphs should share a kernel\nal.mtp\nal.mtp\n')
        # So does the same graph with another species count, from another list.
        more.write_text('al2.mtp\n')
        first = build()
        assert len(first[0].split()) == 3 and first[1].split()[1:] == [str(model), str(two)]
        more.write_text('# Only all lists together must name a model.\n')
        changed = d / 'changed.mtp'
        model.rename(changed)
        manifest.write_text('changed.mtp\n')
        second = build()
        assert second[0] == first[0] and second[1].split()[1:] == [str(changed)]
        changed.unlink()
        assert build(False) == second  # A still-listed file is required.
        shutil.copyfile(root / 'test/self-test/learned.mtp', changed)
        third = build()
        assert third[0] != second[0] and third[1] == second[1]
        assert build() == third
    print('CPU registry rebuild passed')


if __name__ == '__main__':
    main()
