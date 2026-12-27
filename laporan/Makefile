# make        : kompilasi main.tex menjadi main.pdf
# make watch  : kompilasi ulang otomatis setiap ada perubahan
# make clean  : hapus berkas sementara (main.pdf tetap ada)
# make distclean : clean, ditambah main.pdf dan IEEEtran unduhan

MAIN  := main
BUILD := build
TEXMF := .texmf
CTAN  := https://mirrors.ctan.org/macros/latex/contrib/IEEEtran

LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=$(BUILD)

# Pakai IEEEtran dari TeX Live jika terpasang; jika tidak, unduh dari CTAN.
ifeq ($(and $(shell kpsewhich IEEEtran.cls),$(shell kpsewhich IEEEtran.bst)),)
IEEE := $(TEXMF)/IEEEtran.cls $(TEXMF)/IEEEtran.bst
export TEXINPUTS := $(CURDIR)/$(TEXMF):$(TEXINPUTS):
export BSTINPUTS := $(CURDIR)/$(TEXMF):$(BSTINPUTS):
endif

SOURCES := $(MAIN).tex references.bib $(wildcard img/*.png)

.PHONY: all watch clean distclean
.DELETE_ON_ERROR:

all: $(MAIN).pdf

$(MAIN).pdf: $(SOURCES) $(IEEE)
	$(LATEXMK) $(MAIN).tex
	cp $(BUILD)/$(MAIN).pdf $@

$(TEXMF)/IEEEtran.cls:
	mkdir -p $(TEXMF)
	curl -fsSL -o $@ $(CTAN)/IEEEtran.cls

$(TEXMF)/IEEEtran.bst:
	mkdir -p $(TEXMF)
	curl -fsSL -o $@ $(CTAN)/bibtex/IEEEtran.bst

watch: $(IEEE)
	$(LATEXMK) -pvc -view=none -e '$$success_cmd="cp $(BUILD)/$(MAIN).pdf $(MAIN).pdf"' $(MAIN).tex

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -rf $(TEXMF) $(MAIN).pdf
