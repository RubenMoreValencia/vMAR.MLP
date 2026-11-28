\name{vmar_mlp_evaluate_actions}
\alias{vmar_mlp_evaluate_actions}
\title{Evaluate a fixed set of actions without training}
\usage{vmar_mlp_evaluate_actions(network, state, actions, allowed = rep(TRUE, nrow(actions)))}
\arguments{
\item{network}{An existing vmar_mlp network with scalar output.}
\item{state}{A finite numeric state encoding.}
\item{actions}{Numeric matrix with one candidate action encoding per row.}
\item{allowed}{Logical vector of permitted actions.}
}
\value{List with values (NA for excluded actions), choice (one-based action index), and evaluated.}
\description{Read-only estimation of action values using the existing MLP predictor.}
\details{Deterministic ties select the first permitted action. Does not train or update memory.}
\examples{
net <- vmar_mlp_create(c(3, 1), output_activation = "identity")
vmar_mlp_evaluate_actions(net, c(1, 2), matrix(c(0, 1), ncol = 1))
}
