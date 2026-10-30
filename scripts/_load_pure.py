import io, os, ast
def load():
    """Load the generator's pure text functions without importing vLLM."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = io.open(os.path.join(here, "run_dialogue_generation.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    want = {"polish","clean_line","speakable_numbers","strip_role_label","repeats_own_line",
            "matter_line","opener_line","pick_name","turn_is_bad","benign_asks_unsafely",
            "amounts_keep_one_number", "drop_victim_word", "native_role",
            "role_for_gender", "role_is_english", "speaks_as_other_party", "given_name", "korean_amount_form",
            "vi_pronoun_wrong", "ko_impolite", "role_is_english", "repeats_own_line", "style_rule",
            "purity", "tts_rule", "gender_rule", "salvage_fragment",
            "repeats_number", "_flat", "vi_named_wrong", "line_needs_redo",
            "redo_hint", "REDO_FIX",
            "victim_sys", "fraud_sys", "legit_sys", "stage_intent", "without_hosts",
            "topic_bad", "TOPIC_RECEIVED_CALL", "TOPIC_DEMAND",
            "strip_identifier", "topic_identifier_hit", "TOPIC_CUT",
            "turn_needs_redo", "repeats_own_line", "repeats_number", "family_name", "_toks",
            "FIRST_NAMES", "SURNAMES"}
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mod = getattr(n, "module", "") or ""
            if any(a.name.startswith(("vllm", "transformers")) for a in n.names) or \
               mod.startswith(("vllm", "transformers")):
                continue
            keep.append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            keep.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in want:
            keep.append(n)
    import sys as _s; _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ns = {"__name__": "gensub", "__file__": os.path.join(here, "run_dialogue_generation.py")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<gensub>", "exec"), ns)
    return ns
