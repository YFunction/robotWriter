import sys
filepath = sys.argv[1] if len(sys.argv) > 1 else 'rl_finetune/try_tianshou.py'
lines = open(filepath, 'r', encoding='utf-8').readlines()
new_lines = []
in_main = False
for line in lines:
    if line.strip() == "if __name__ == '__main__':":
        in_main = True
        new_lines.append(line)
        continue
    if in_main:
        s = line.rstrip('\n')
        if s == '':
            new_lines.append('\n')
        elif s[0] != ' ' and s[0] != '\t':
            new_lines.append('    ' + s + '\n')
        else:
            new_lines.append(line)
    else:
        new_lines.append(line)
open(filepath, 'w', encoding='utf-8').writelines(new_lines)
print('Done')
