git apply /solution/gold.patch && make -C BaseTools/Source/C -j8 EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17" >/dev/null 2>&1; bash -c 'source edksetup.sh >/dev/null' >/dev/null 2>&1
