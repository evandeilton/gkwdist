# Internal: give a d/p/q result the shape attributes of the matching input.
#
# Base R's density, distribution, and quantile functions take attributes from
# the first argument whose length equals that of the recycled output, whether or
# not it has any:
#   dbeta(matrix(x, 2, 2), 2, 3)       -> keeps dim & dimnames
#   dbeta(0.5, matrix(1:4, 2, 2), 2)   -> keeps dim from alpha
#   dbeta(0.5, c(a = 1), 2)            -> no names: x already has length 1
#   dbeta(ts(x), 2, 3)                 -> keeps tsp & class = "ts"
# The same argument is selected here. Only `dim`, `dimnames`, `names`, and
# `tsp` / `ts` are carried over.
#
# @param out The numeric vector returned by the C++ routine.
# @param x   The first argument of the calling function (x, q, or p).
# @param ... Optional recycled parameter arguments to inspect if `x` is shorter
#   than `out`.
# @return `out`, carrying matching structural attributes.
# @noRd
.shape_like <- function(out, x, ...) {
  n_out <- length(out)
  src <- NULL
  for (a in list(x, ...)) {
    if (length(a) == n_out) {
      src <- a
      break
    }
  }
  if (is.null(attributes(src))) {
    return(out)
  }
  d <- attr(src, "dim")
  if (!is.null(d)) {
    dim(out) <- d
    dn <- attr(src, "dimnames")
    if (!is.null(dn)) dimnames(out) <- dn
  }
  nm <- attr(src, "names")
  if (!is.null(nm)) names(out) <- nm
  tsp_val <- attr(src, "tsp")
  if (!is.null(tsp_val)) {
    attr(out, "tsp") <- tsp_val
    if (inherits(src, "ts")) class(out) <- class(src)
  }
  out
}
