import jax
import flax.nnx as nnx
from pathlib import Path

from helper import MiniGPT, generate_story

model = MiniGPT()

import orbax
from orbax import checkpoint

from jax.sharding import SingleDeviceSharding

device = jax.devices()[0]
print(f"Prediction device: {device}")
sharding = SingleDeviceSharding(device)

restore_args = jax.tree_util.tree_map(
    lambda _: checkpoint.ArrayRestoreArgs(sharding=sharding),
    nnx.state(model),
)

nnx.state(model)


checkpoint_path = Path(__file__).resolve().with_name("small_checkpoint.orbax")
checkpointer = orbax.checkpoint.PyTreeCheckpointer()

restored_state = checkpointer.restore(
    checkpoint_path,
    item=nnx.state(model),
    restore_args=restore_args)

nnx.update(model,restored_state)


def create_story(story_prompt, temperature, max_new_tokens):
    return generate_story(model, story_prompt, temperature, max_new_tokens)


import gradio as gr

demo = gr.Interface(
    fn=create_story,
    inputs=[
        gr.Textbox(label="Story Prompt"),         
        gr.Slider(
            minimum=0, maximum=1.0, value=0.8, step=0.01, label="Temperature"
        ),
        gr.Slider(minimum=0, maximum=200, value=10, step=1, label="Max Tokens"
        )
    ],
    outputs=gr.Textbox(label="Output from MiniGPT"),
    # outputs=["text"]
)

# demo.launch(share=True)
demo.launch(share=False, server_name="127.0.0.1")