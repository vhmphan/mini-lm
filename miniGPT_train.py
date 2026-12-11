import jax
import jax.numpy as jnp
import flax.nnx as nnx
import grain.python as pygrain
import tiktoken

import optax
import orbax

from helper import MiniGPT, load_and_preprocess_data, generate_text

import argparse
from pathlib import Path

from jax.sharding import SingleDeviceSharding
from orbax import checkpoint

parser = argparse.ArgumentParser()
parser.add_argument("--cont", type=int, metavar="EPOCH",
                    help="Load small_checkpoint_EPOCH.orbax")
args = parser.parse_args()
if args.cont is not None and args.cont < 0:
    parser.error("--cont must be zero or greater")

start_epoch = args.cont if args.cont is not None else 0
checkpoint_dir = Path(__file__).resolve().parent

maxlen=128
tokenizer = tiktoken.get_encoding("gpt2")
max_stories=640

text_dl, batches_per_epoch = load_and_preprocess_data(
    file_path='TinyStories-1000.txt',
    batch_size=32,
    maxlen=128,
    max_stories=max_stories,
    shuffle=False,
    seed=42
)

model = MiniGPT()

checkpointer = checkpoint.PyTreeCheckpointer()

if args.cont is not None:
    resume_path = checkpoint_dir / f"small_checkpoint_{start_epoch}.orbax"
    state = nnx.state(model)
    sharding = SingleDeviceSharding(jax.devices()[0])
    restore_args = jax.tree_util.tree_map(
        lambda _: checkpoint.ArrayRestoreArgs(sharding=sharding),
        state,
    )
    restored_state = checkpointer.restore(
        resume_path, item=state, restore_args=restore_args
    )
    nnx.update(model, restored_state)
    print(f"Loaded weights from {resume_path}")

def loss_fn(model, batch):
    inputs = jnp.maximum(batch[:, :-1], 0)   # -1 → 0 so the embedding lookup works
    targets = batch[:, 1:]

    mask = targets >= 0                      # True only at real tokens
    logits = model(inputs)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.maximum(targets, 0))
    loss = (losses * mask).sum() / mask.sum()
    return loss, logits


num_epochs=200
total_steps = batches_per_epoch * num_epochs
warmup_steps = max(1, total_steps // 10)  # 10% warmup
print(f"Total training steps: {total_steps:,}")
print(f"Warmup steps: {warmup_steps:,}")

lr_schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=3e-4,
    warmup_steps=warmup_steps,
    decay_steps=total_steps,
    end_value=1e-5
)


optimizer = nnx.Optimizer(
    model,
    optax.adamw(learning_rate=lr_schedule, weight_decay=0.01)
)


metrics = nnx.MultiMetric(
    loss=nnx.metrics.Average('loss'),
)


# @nnx.jit
# def train_step(model, optimizer, metrics, batch):
#     grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
#     (loss, logits), grads = grad_fn(model, batch)

#     metrics.update(loss=loss, logits=logits, labels=batch[1])
#     optimizer.update(grads)

@nnx.jit
def train_step(model, optimizer, metrics, batch):
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)
    metrics.update(loss=loss)
    optimizer.update(grads)


metrics_history = {'train_loss': []}

prep_target_batch = jax.vmap(
    lambda tokens: jnp.concatenate((tokens[1:], jnp.array([0]))))

from time import perf_counter
training_start = perf_counter()


for epoch in range(num_epochs):
    step = 0
    for batch in text_dl:
        input_batch = jnp.array(jnp.array(batch).T).astype(jnp.int32)
        target_batch = prep_target_batch(
            jnp.array(jnp.array(batch).T)).astype(jnp.int32)
        print(".", end="")
        # train_step(model, optimizer, metrics, (input_batch, target_batch))
        train_step(model, optimizer, metrics, jnp.asarray(batch, dtype=jnp.int32))

        step += 1

    for metric, value in metrics.compute().items():
        metrics_history[f"train_{metric}"].append(value)
    metrics.reset()

    print(f"Epoch {start_epoch + epoch + 1}/{start_epoch + num_epochs}, "
        f"Loss: {metrics_history['train_loss'][-1]:.4f}")

print(f"Total training time: {(perf_counter() - training_start) / (num_epochs):.2f} s/epoch")

import matplotlib.pyplot as plt
plt.plot(metrics_history['train_loss'])
plt.title('Training Loss — %d steps, %d stories' % (num_epochs, max_stories))
plt.xlabel('Step')
plt.ylabel('Loss')
plt.yscale('log')
plt.savefig('fg_loss.png')

checkpoint_path = Path.cwd() / f"small_checkpoint_{start_epoch + num_epochs}.orbax"
checkpointer = orbax.checkpoint.PyTreeCheckpointer()

checkpointer.save(checkpoint_path, nnx.state(model), force=True)
print(f"Model saved as {checkpoint_path}")

loss_path = Path.cwd() / f"loss_{start_epoch + 1}_{start_epoch + num_epochs}.txt"

with loss_path.open("w", encoding="utf-8") as file:
    file.write("epoch\ttrain_loss\n")
    for epoch, loss in enumerate(
        metrics_history["train_loss"], start=start_epoch + 1
    ):
        file.write(f"{epoch}\t{float(loss):.8f}\n")

print(f"Loss history saved to {loss_path}")