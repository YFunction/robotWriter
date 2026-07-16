"""Comprehensive fix for try_tianshou.py indentation issues"""
import re

with open('rl_finetune/try_tianshou.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix 1: SubprocVectorEnv -> DummyVectorEnv
content = content.replace('SubprocVectorEnv', 'DummyVectorEnv')

# Fix 2: Remove stray 4-space indent before if/elif at module level
# Pattern: "    if args.which_tool" at start of line -> "if args.which_tool"
content = re.sub(r'\n    (if args\.which_tool)', r'\n\1', content)
content = re.sub(r'\n    (elif args\.which_tool)', r'\n\1', content)

# Fix 3: "tool = tools." after a dedented if should have 4-space indent
content = re.sub(r'\n(if args\.which_tool.*):\ntool =', r'\n\1:\n    tool =', content)
content = re.sub(r'\n(elif args\.which_tool.*):\ntool =', r'\n\1:\n    tool =', content)

# Fix 4: Fix continuation lines under tool assignments  
# These should have proper indentation
content = re.sub(r'\n    tool = tools\.(Writing_Brush|Ellipse|Chisel_Tip_Marker).*',
                 lambda m: m.group(0), content)

with open('rl_finetune/try_tianshou.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Comprehensive fix applied")
