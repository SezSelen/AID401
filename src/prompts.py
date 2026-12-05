"""Owner: C · Week 2. All prompts live here so runs are reproducible."""


def format_options(options):
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def baseline(item):
    return (f"You are an industrial inspector looking at a {item['cls']}.\n"
            f"{item['question']}\n{format_options(item['options'])}\n"
            "Answer with the option letter only.")


def propose_region(item):
    # TODO (C): ask the VLM where a defect might be (e.g. 3x3 grid cell or box)
    return f"Where on this {item['cls']} could a defect be? Answer with a box [x1,y1,x2,y2]."


def zoom_check(item):
    # TODO (C): image 1 = zoomed region, image 2 = same region from a normal reference
    return ("Image 1 is a zoomed region of a part, image 2 is the same region of a normal part. "
            "Does image 1 contain a defect? Answer yes or no.")
