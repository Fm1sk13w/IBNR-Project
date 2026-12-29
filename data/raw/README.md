# Raw example triangles

The two CSV files reproduce the observed claims amounts from the published
tables cited below. Each has 10 accident-year rows and 10 development-age
columns (55 observed amounts). Accident years are indexed from 1 to 10,
as in the project notation; these labels identify the origin-year rows rather
than actual calendar years. Blank cells represent unobserved future development
and are read as NaN. No values are imputed or rescaled.

## GenIns — genins_cumulative.csv

- **Source:** Mack, T. (1993), *Distribution-free calculation of the standard
  error of chain ladder reserve estimates*, ASTIN Bulletin 23(2), 213–225.
  Section 4, Table 1, p. 221 (Taylor and Ashe, 1983 example).
  DOI: [10.2143/AST.23.2.2005092](https://doi.org/10.2143/AST.23.2.2005092).
- **Format:** Cumulative claims amounts, in the original numerical units of
  Table 1. The table does not identify a currency. Mack's Table 2 reports
  reserve estimates in thousands of these units; the CSV values are not
  divided by 1,000.
- **Peculiarities:** The source triangle is already cumulative. Only the
  observed claims entries are stored, not the published development factors
  or reserve estimates.

## RAA — raa_incremental.csv

- **Source:** England, P. D., and Verrall, R. J. (2002), *Stochastic claims
  reserving in general insurance*, British Actuarial Journal 8(3), 443–518.
  Section 7.2.4, Table 1, p. 464 (Historical Loss Development Study, 1991;
  Automatic Facultative General Liability, excluding asbestos and
  environmental claims).
  DOI: [10.1017/S1357321700003809](https://doi.org/10.1017/S1357321700003809).
- **Format:** Incremental claims amounts, in the original numerical units of
  Table 1. No currency or multiplier is identified in the table; the values
  are stored exactly as printed, without thousands separators. The adjacent
  reserve column and development factors are not included.
- **Peculiarities:** The negative incremental amount of -103 at accident
  year 2, development age 7 is retained. The Triangle class accepts it and
  emits a NegativeIncrementalPaymentsWarning.
- **Data type ambiguity:** Table 1 in Section 7.2 labels the amounts
  "Claim payments", whereas Section 10.12 describes the example as "incurred
  data" (paid losses plus aggregate case estimates). This ambiguity is
  retained without attempting to resolve it. The data are used as a
  published numerical benchmark, not relabelled as verified paid claims.

## Verification

The 55 observed entries in each file were compared with the PDF table images
and the extracted text. The files are intentionally small and are supplied
directly with the repository.

TO DO: Obtain an independent, digit-by-digit comparison of both CSV files
with the original PDF tables by a second group member, as required by issue #7.
