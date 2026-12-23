# Note of 2026-12-23: retraction notices in the real-case rows

The tables in this folder are unchanged. Their numbers stand as they were made in November 2026.

Some citing works in the data are not research papers. They are publishers' notices saying that a paper is retracted, and each such notice cites the paper it retracts. The labels count that citation as a positive, although it is not a suspicious citation.

A count made on 2026-12-23 found these notices in the real-case rows of the tables here:

- Main view (the scored test citations): 21 of the 2,255 positives are citations by such a notice of the paper it retracts.
- Cold-start view (test citations of newly published works): 136 of the 1,525 positives are such citations.
- The control that ranks citations by the citing work's reference count, fewest first (row `citing_ref_count`), finds 14 positives among its first 100 citations. All 14 are such notices, each citing only the paper it retracts. The rule below takes all 14 out.

A first count, made on 2026-12-22, found 19 and 132 and took out 12 of the 14, because its comparison of titles cut the first letters off some titles.

From 2026-12-23 on, later real-case readings leave out every citation whose citing work is a notice about the work it cites, whether it is labelled positive or not. A citing work counts as such a notice when its title starts with a notice word (retracted, retraction, withdrawn, withdrawal, removed, removal, expression of concern, erratum, corrigendum, correction, addendum, notice of, publisher's note), and the rest of its title, after that word, equals the title of the work it cites. A retracted research paper that cites other papers is not such a notice and stays in.

The tables here were not remade with this rule.
