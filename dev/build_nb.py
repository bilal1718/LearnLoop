import json, sys, re
src = open('nb_cells.py').read()
import demo_bank
facts = json.load(open('demo_bank_facts.json'))
nb_src = open('demo_bank.py').read()
neigh = nb_src[nb_src.index('# REAL, well-known'):]  # NEIGHBOURS + PAKISTAN_FACTS
data = ('# FICTIONAL. "Demo Bank" does not exist. Every fact below was invented for this demo (same as demo_bank_facts.json).\n'
        'DEMO_BANK = ' + json.dumps(facts['facts'], indent=1, ensure_ascii=False) + '\n\n' + neigh)
src = src.replace('__DATA__', data.strip())
cells = []
for chunk in re.split(r'^# %%', src, flags=re.M)[1:]:
    if chunk.startswith(' [markdown]'):
        body = chunk[len(' [markdown]'):].strip('\n')
        lines = [l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n')]
        cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": chunk.strip('\n')})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
# plain script for testing
code = "\n\n".join(c["source"] for c in cells if c["cell_type"] == "code")
open(sys.argv[2], 'w').write(code)
