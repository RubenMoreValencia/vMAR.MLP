"""Run after configuring VMAR_MLP_LIBRARY and pip installing python/."""
from vmar_mlp import NativeLibrary, Network, temporal_windows

native = NativeLibrary()
with Network(native, (2, 6, 2), ("tanh", "identity"), seed=17) as net:
    samples = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
    targets = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
    print("Before:", net.loss_gradient(samples, targets)[0])
    result = net.train(samples, targets, target_time=2., nominal_step=.1)
    print("Status, final loss:", result["status"], result["final_loss"])
    print("Prediction:", net.predict([1., 0.]))
    print("Trace length:", len(result["trace"]))

with Network(native, (2, 1), ["identity"], seed=1) as q:
    q.parameters = (2., 3., 0.)
    print("Q(state=1, actions=1,2):", q.evaluate_actions([1.], [[1.], [2.]]))

print("Temporal windows:", temporal_windows(native, [[1., 4.], [2., 5.], [3., 6.]], 2))
