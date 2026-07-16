"""Fix try_tianshou.py for Windows: use DummyVectorEnv instead of SubprocVectorEnv"""
import sys

filepath = sys.argv[1]
with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Remove the if __name__ block and freeze_support lines we added
content = content.replace(
    "if __name__ == '__main__':\n    from multiprocessing import freeze_support\n    freeze_support()\n    \n    args = parse_args()",
    "args = parse_args()"
)

# 2. Un-indent all lines that were erroneously indented by 4 spaces
lines = content.split('\n')
fixed_lines = []
for line in lines:
    if line.startswith('    ') and not line.startswith('        '):
        # Lines that should be at module level
        stripped = line.strip()
        if stripped and not stripped.startswith('#') and not stripped.startswith('if ') and not stripped.startswith('else') and not stripped.startswith('elif'):
            # Check if this was originally a module-level line
            line = line[4:]
    fixed_lines.append(line)

content = '\n'.join(fixed_lines)

# 3. Now just replace SubprocVectorEnv with DummyVectorEnv for train
content = content.replace('train_envs = SubprocVectorEnv', 'train_envs = DummyVectorEnv')

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Fixed: SubprocVectorEnv -> DummyVectorEnv')
