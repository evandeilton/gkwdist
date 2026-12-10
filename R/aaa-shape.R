# Internal: give a d/p/q result the shape attributes of the matching input.
#
# Base R's density, distribution, and quantile functions copy structural
# attributes (`dim`, `dimnames`, `names`, `tsp` / `ts` class) from the first
# argument whose length matches the recycled output and carries attributes:
#   dbeta(matrix(x, 2, 2), 2, 3)         -> keeps dim & dimnames
#   dbeta(0.5, matrix(1:4, 2, 2), 2)     -> keeps dim from recycled alpha
#   dbeta(ts(x), 2, 3)                   -> keeps tsp & class = "ts"
#   dbeta(c(a = .2, b = .5), 2, 3)       -> keeps names
#
# When a recycled parameter makes the output longer than an attributed input
# (and has no attributes itself), the attributes are dropped, matching base R.
#
# @param out The numeric vector returned by the C++ routine.
# @param x   The first argument of the calling function (x, q, or p).
# @param ... Optional recycled parameter arguments to inspect if `x` does not
#   supply attributes at length `length(out)`.
# @return `out`, carrying matching structural attributes.
# @noRd
.shape_like <- function(out, x, ...) {
  n_out <- length(out)
  src <- NULL
  if (length(x) == n_out && !is.null(attributes(x))) {
    src <- x
  } else if (...length() > 0L) {
    args <- list(...)
    for (a in args) {
      if (length(a) == n_out && !is.null(attributes(a))) {
        src <- a
        break
      }
    }
  }
  if (is.null(src)) {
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
