# PPO minibatch memory check

The league CLI passes `--minibatches` to `PPOConfig`. The shared `PPO.update` shuffles environment lanes each epoch and splits them into up to that many groups. Observations and actions are selected along the lane axis before evaluation. Each group keeps the full time axis for recurrent scoring. The source rollout remains live during the update, so the flag bounds the lane count of an evaluation call while the rollout still occupies memory. [League configuration](__main__.py#L164) · [Shared update](../ppo.py#L166) · [League evaluator](actor.py#L56)

One synthetic recurrent PPO update ran on the arm64 Mac CPU with PyTorch 2.15.0, five lanes, three time steps, one epoch, and two minibatches. The two evaluation calls received shapes `(3, 3)` and `(3, 2)` in `(time, lanes)` order. Both optimizer steps completed and the reported metrics were finite. The run used generated tensors and a toy GRU.

The supplied 51 GB figure covers a league run at 16,384 lanes and 160 brain steps. It is a single aggregate reading. This check provides neither a per-component league memory measurement nor a lane-capacity estimate for the 98 GB and 24 GB GPUs.
