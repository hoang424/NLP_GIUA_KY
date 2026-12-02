import json
import os
import subprocess
import sys
import tempfile
import traceback

if getattr(sys, "frozen", False):
    _HERE = os.path.dirname(os.path.abspath(sys.executable))
else:
    _HERE = os.path.dirname(os.path.abspath(__file__))

_VENV_PY = os.path.join(_HERE, ".venv", "Scripts", "python.exe")

if not getattr(sys, "frozen", False) and os.path.exists(_VENV_PY):
    if os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(_VENV_PY)):
        os.chdir(_HERE)
        raise SystemExit(subprocess.call([_VENV_PY, os.path.abspath(__file__), *sys.argv[1:]]))

# Prevent crashes when libraries write to stdout/stderr in --windowed mode
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _run_self_test(report_path: str) -> int:
    try:
        from app.ui_app import NLPHelperApp
        from app.nlp_engine import (
            run_med,
            run_ner_spacy,
            run_pos_tagging,
            run_semi_supervised,
            run_text_preprocess,
        )

        app = NLPHelperApp()
        app.update()
        app.destroy()

        r1 = run_text_preprocess("Tiếng Việt là ngôn ngữ giàu đẹp.", "tiếng việt ... là")
        assert len(r1.preview_pngs) == 1

        r_pos = run_pos_tagging("Sinh viên học xử lý ngôn ngữ tự nhiên.")
        assert len(r_pos.summary_text) > 0

        r_med = run_med("cat", "cut", 1)
        assert "= 1" in r_med.summary_text

        r_semi = run_semi_supervised(
            None,
            "Rất tốt | pos\nTuyệt vời | pos\nQuá tệ | neg\nRất xấu | neg\nKhá ổn",
        )
        assert len(r_semi.preview_pngs) == 1

        sample_ann = [
            {
                "data": {"text": "Tôi học ở Đại học A."},
                "annotations": [
                    {
                        "result": [
                            {
                                "type": "labels",
                                "value": {"start": 10, "end": 19, "labels": ["ORG"]},
                            }
                        ]
                    }
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_json = os.path.join(tmp, "ann.json")
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(sample_ann, f, ensure_ascii=False)
            r_ner = run_ner_spacy(tmp_json, "Tôi học ở Đại học A.", epochs=2)
            assert "Epoch 02/2" in r_ner.summary_text

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("SELF_TEST_PASSED")
        return 0
    except Exception:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        return 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        idx = sys.argv.index("--self-test")
        rpt = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else os.path.join(_HERE, "self_test_report.txt")
        raise SystemExit(_run_self_test(rpt))
    elif "--smoke-test" in sys.argv:
        from app.ui_app import NLPHelperApp
        app = NLPHelperApp()
        app.update()
        print("SMOKE_OK:", app.title())
        app.destroy()
    else:
        from app.ui_app import NLPHelperApp
        app = NLPHelperApp()
        app.mainloop()
