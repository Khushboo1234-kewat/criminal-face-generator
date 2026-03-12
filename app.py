
# ===== Imports =====
import os
import random
import torch
import numpy as np
from PIL import Image
import gradio as gr
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"

safe_negative_prompt = (
    "nude, nsfw, violence, gore, blood, drugs, weapons, terrorism, "
    "hate speech, illegal activities, low quality, blurry"
)

DEFAULT_PROMPTS = [
    "portrait of a person, realistic, detailed",
    "portrait photo studio lighting",
    "serious face realistic lighting"
]

class CriminalFaceGen:

    def __init__(self):

        model_id = "runwayml/stable-diffusion-v1-5"

        print("Loading model...")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device=="cuda" else torch.float32,
            safety_checker=None
        )

        self.pipe = self.pipe.to(device)

        self.base_image=None
        self.base_prompt=""
        self.seed=None

        os.makedirs("faces",exist_ok=True)

    def generate_base(self,prompt,seed):

        if not prompt:
            prompt=random.choice(DEFAULT_PROMPTS)

        if not seed:
            seed=random.randint(1,999999)

        seed=int(seed)

        self.seed=seed
        self.base_prompt=prompt

        generator=torch.Generator(device).manual_seed(seed)

        image=self.pipe(

            prompt=prompt,
            negative_prompt=safe_negative_prompt,
            num_inference_steps=25,
            generator=generator

        ).images[0]

        path=f"faces/base_{seed}.png"

        image.save(path)

        self.base_image=image

        return image,path,"Base face generated"

    def apply_mods(self,age,disguise,emotion,aging,glasses,beard,hat,hoodie):

        if self.base_image is None:

            return None,None,"Generate base first"

        mods=[]

        if age!="None":
            mods.append(age)

        if disguise!="None":
            mods.append(disguise)

        if emotion!="None":
            mods.append(emotion)

        if glasses:
            mods.append("glasses")

        if beard:
            mods.append("beard")

        if hat:
            mods.append("hat")

        if hoodie:
            mods.append("hoodie")

        prompt=self.base_prompt+","+",".join(mods)

        generator=torch.Generator(device).manual_seed(self.seed)

        image=self.pipe(

            prompt=prompt,
            negative_prompt=safe_negative_prompt,
            num_inference_steps=25,
            generator=generator

        ).images[0]

        path=f"faces/mod_{self.seed}.png"

        image.save(path)

        return image,path,"Modified face generated"

facegen=CriminalFaceGen()

with gr.Blocks() as app:

    gr.Markdown("# Criminal Face Generator")

    with gr.Tab("Generate"):

        prompt=gr.Textbox(label="Description")

        seed=gr.Textbox(label="Seed")

        gen_btn=gr.Button("Generate")

        base_img=gr.Image()

        file1=gr.File()

        status1=gr.Textbox()

    with gr.Tab("Modify"):

        age=gr.Dropdown(
            ["None","Child","Teen","Adult","Old"],
            value="None"
        )

        disguise=gr.Dropdown(
            ["None","Hat","Mask","Sunglasses"],
            value="None"
        )

        emotion=gr.Dropdown(
            ["None","Happy","Angry","Sad"],
            value="None"
        )

        aging=gr.Slider(-20,20,value=0)

        glasses=gr.Checkbox(label="Glasses")

        beard=gr.Checkbox(label="Beard")

        hat=gr.Checkbox(label="Hat")

        hoodie=gr.Checkbox(label="Hoodie")

        mod_btn=gr.Button("Apply")

        mod_img=gr.Image()

        file2=gr.File()

        status2=gr.Textbox()

    gen_btn.click(
        facegen.generate_base,
        inputs=[prompt,seed],
        outputs=[base_img,file1,status1]
    )

    mod_btn.click(
        facegen.apply_mods,
        inputs=[age,disguise,emotion,aging,glasses,beard,hat,hoodie],
        outputs=[mod_img,file2,status2]
    )

if __name__=="__main__":
    app.launch(server_name="0.0.0.0",server_port=7860)
