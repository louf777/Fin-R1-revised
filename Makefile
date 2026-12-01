.PHONY: check install-eval install-sft install-verl audit smoke-eval help

help:
	@echo "make check        - offline repository sanity checks"
	@echo "make install-sft  - clone/install LlamaFactory"
	@echo "make install-verl - clone/install verl"
	@echo "make install-eval - install EvalScope + Fin-R1 adapter"
	@echo "make audit        - train/eval overlap audit"
	@echo "make smoke-eval   - offline evaluation smoke test"

check:
	bash scripts/check_repo.sh

install-sft:
	bash environment/install_llamafactory.sh

install-verl:
	bash environment/install_verl.sh

install-eval:
	bash evaluation/evalscope/install.sh

audit:
	python3 data/scripts/audit_train_eval_overlap.py

smoke-eval:
	bash evaluation/evalscope/smoke_test.sh
