"""Run the Janus training and evaluation interfaces with synthetic tensors."""
import torch

from janus import Janus, evaluate, train


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = Janus()
    training = [(
        torch.randn(2, 4, 96),
        torch.zeros(2, 4, dtype=torch.bool),
        torch.tensor([[1, 2, 3, 4], [2, 3, 4, 1]]),
    )]
    validation = [(
        torch.randn(2, 4, 96),
        torch.zeros(2, 4, dtype=torch.bool),
        torch.tensor([[3, 1, 2, 4], [2, 4, 1, 3]]),
    )]
    labels = torch.zeros(2, 292, dtype=torch.bool)
    labels[0, [0, 2]] = True
    labels[1, 1] = True
    papers = [(
        torch.randn(2, 3, 96),
        torch.tensor([[False, False, True], [False, False, False]]),
        labels,
    )]
    print("Validation CE:", train(model, training, validation, epochs=1))
    print("Paper-level metrics:", evaluate(model, papers))


if __name__ == "__main__":
    main()
