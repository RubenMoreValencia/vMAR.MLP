\name{vmar_mlp_temporal_windows}
\alias{vmar_mlp_temporal_windows}
\title{Build supervised temporal windows}
\usage{vmar_mlp_temporal_windows(series, lag, horizon = 1L)}
\arguments{
\item{series}{Numeric matrix with chronological rows and channel columns.}
\item{lag}{Positive integer length of input history.}
\item{horizon}{Positive integer forecast horizon.}
}
\value{List of sample-major matrices x, y and one-based target_index.}
\description{Forms temporal supervised inputs without changing learning dynamics or neural memory.}
\details{Inputs are ordered by time then channel; preprocess only from training history to prevent leakage.}
\examples{
vmar_mlp_temporal_windows(matrix(1:10, ncol = 2), lag = 2, horizon = 1)
}
