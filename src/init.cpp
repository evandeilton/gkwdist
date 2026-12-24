#include <Rcpp.h>
#include <R_ext/Rdynload.h>

// Native routines are reachable only through their registered symbol objects,
// never by a character-string lookup.
// [[Rcpp::init]]
void gkwdist_force_symbols(DllInfo* dll) {
  R_forceSymbols(dll, TRUE);
}
