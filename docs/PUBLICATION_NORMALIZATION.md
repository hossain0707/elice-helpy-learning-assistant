# Publication normalization supplement

The first public export converted some UTF-8 files from CRLF to LF before committing. That changed file SHA-256 values while preserving parsed JSON values and model-generated strings. The original export note mentioned a machine-path removal but did not fully document this line-ending conversion.

For example, `research/rag_v1/corpus.json` has public SHA-256 `f85fe15e66e30cb33076cccfee26b4f24eb000a2d39de1621e273368698522f2`; its label manifest retains the original source hash `659cdf05cfd7f2269081d4dc10a1fc36be25b32fef834e7e9a7f6c3ce6e17905`. Converting public LF endings back to CRLF reconstructs that exact source hash. The original private file was also compared and its parsed content matches.

The updated verifier accepts the recorded corpus hash only when the public bytes or that explicit line-ending reconstruction matches. It does not rewrite labels, historical manifests or experimental records. `RELEASE_MANIFEST.json` separately hashes the actual current public bytes. Other historical source manifests may retain pre-export byte hashes and should not be confused with the current release manifest.

All six selected checkpoint members already retain their exact original bytes and hashes; no line-ending reconstruction is used for model or tokenizer files. No Git history rewriting was performed.
