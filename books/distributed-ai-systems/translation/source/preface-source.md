# Preface

> English source extracted from PDF pages 32-37.

<!-- PDF page 32 -->

Preface
Large AI models now reach billions or even trillions of parameters. Training and serving them
is no longer a single-GPU exercise—it is a distributed systems problem. You need to reason
about GPU memory, high-speed interconnects, collective communication, job schedulers,
inference batching, and production observability, often in the same week. Many resources
explain one layer well: a training framework here, an inference engine there, a Kubernetes
guide somewhere else. What has been missing is a single path from distributed training
through inference to production serving, with runnable code you can execute on your own
hardware.
This book is that path. Complete with hands-on code examples, it guides you to build
distributed AI systems from the ground up—covering everything from distributed training and
inference to production serving. The goal is not to memorize APIs, but to build intuition: why
gradient synchronization hangs, when FSDP beats DDP, how PagedAttention changes serving
economics, what to profile before you tune. If you work through the examples chapter by
chapter, you will be able to scale workloads from a single GPU to a multi-node cluster and
deploy inference systems that are faster, more memory-efficient, and easier to operate. The
frameworks will keep evolving; the systems patterns in this book are what endure.
Who this book is for
This book is for ML engineers, AI researchers, and DevOps engineers who need to train or serve
large AI models at scale. Platform engineers, HPC cluster administrators, and cloud architects
will be able to advance their skill set with this guide. A basic understanding of Python and
PyTorch fundamentals is necessary to get started. Prior knowledge of distributed systems,
cluster schedulers, or container orchestration is helpful but not required—the book covers
these concepts from the ground up, starting with resource estimation, data preparation, and
hardware fundamentals.
What this book covers
Chapter 1, Introduction to Modern Distributed AI, introduces resource estimation, data
preparation, and your first distributed training example with PyTorch.
Chapter 2, GPU Hardware, Networking, and Parallelism Strategies, covers GPU architecture, high-
speed interconnects, and the parallelism strategies used throughout the rest of the book.

<!-- PDF page 33 -->

Chapter 3, Distributed Training with PyTorch DDP, walks through data parallelism on single-
node and multi-node clusters, including debugging and performance tuning.
Chapter 4, Scaling with Fully Sharded Data Parallel (FSDP), explains parameter sharding, hybrid
sharding, and checkpointing for memory-efficient training.
Chapter 5, Beyond State Sharding with DeepSpeed and Megatron, covers DeepSpeed ZeRO
optimization and Megatron-style tensor, pipeline, and expert parallelism, and when to choose
each framework.
Chapter 6, Distributed Inference and vLLM, introduces inference fundamentals, PagedAttention,
continuous batching, and tensor/expert parallelism for serving.
Chapter 7, Cross-Request Optimization with SGLang, explores structured generation, radix
attention, and router-based serving optimizations.
Chapter 8, Running Distributed Training with SLURM, shows how to launch and manage multi-
node training jobs on HPC clusters.
Chapter 9, Production LLM Serving Stack, builds a complete serving stack with Kubernetes, GPU
scheduling, routing, and observability.
Chapter 10, Distributed Benchmarking and Performance Optimization, covers benchmarking
methodologies, profiling tools, and systematic performance tuning.
Chapter 11, The Evolving Landscape of Distributed AI, surveys emerging trends including MoE
architectures, edge–cloud coordination, and future directions.
To get the most out of this book
You will need a machine with at least one NVIDIA GPU to run most examples; multi-GPU and
multi-node setups are used in later chapters on distributed training and inference. Linux is the
primary environment throughout, and all code examples use Python with PyTorch. Familiarity
with the command line, virtual environments, and basic deep learning concepts (models,
optimizers, loss functions) will help you move faster.
We recommend cloning the example code repository and working through each chapter's
exercises in order—the early chapters establish hardware and parallelism concepts that later
chapters build on. When you do not have local GPU access, cloud notebooks (such as Kaggle)
with multiple GPUs can substitute for some exercises, as described in Chapter 1. For cluster-
focused chapters, a SLURM environment or a local Kubernetes cluster with GPU nodes is ideal
but not strictly required to understand the launch patterns and configuration.
Preface
xxxii

<!-- PDF page 34 -->

Download the example code files
You can download the example code files for this book from GitHub at https://github.com/
PacktPublishing/Distributed-AI-Systems. If code has been updated since publication, you
will find the latest version on GitHub. You can also download the code files by visiting the
book's page on Packt's website and entering the name of the book in the search box. Follow the
link to the book's product page and check the Support section.
We also have other code bundles from our rich catalog of books and videos available at 
https://github.com/PacktPublishing/. Check them out!
Download the color images
We also provide a PDF file that has color images of the screenshots/diagrams used in this book.
You can download it here: https://packt.link/gbp/9781807301712.
Conventions used
There are a number of text conventions used throughout this book.
CodeInText: Indicates code words in text, database table names, folder names, filenames, file
extensions, pathnames, dummy URLs, user input, and Twitter handles. For example: Mount
the downloaded WebStorm‑10*.dmg disk image file as another disk in your system.
A block of code is set as follows:
import json
from sglang import Engine
llm = Engine(model_path="Qwen/Qwen2.5-0.5B-Instruct")
schema = {
"type": "object",
"properties": {"name": {"type": "string"}, "age": {"type": "number"}},
"required": ["name", "age"],
}
Any command-line input or output is written as follows:
docker pull lmsysorg/sglang:latest-runtime
Bold: Indicates a new term, an important word, or important information. For instance, words
in menus or dialog boxes appear in the text like this. For example: The wordByWord() function
uses regular expressions to separate the words found in each line of the input file.
xxxiii
Preface

<!-- PDF page 35 -->

Get in touch
Feedback from our readers is always welcome.
General feedback: If you have questions about any aspect of this book or have any general
feedback, please email us at customercare@packt.com and mention the book's title in the
subject of your message.
Errata: Although we have taken every care to ensure the accuracy of our content, mistakes do
happen. If you have found a mistake in this book, we would be grateful if you reported this to
us. Please visit http://www.packt.com/submit-errata, click Submit Errata, and fill in the
form.
Piracy: If you come across any illegal copies of our works in any form on the internet, we would
be grateful if you would provide us with the location address or website name. Please contact
us at copyright@packt.com with a link to the material.
If you are interested in becoming an author: If there is a topic that you have expertise in and
you are interested in either writing or contributing to a book, please visit .
Warnings or important notes appear like this.
Note
Preface
xxxiv

<!-- PDF page 36 -->

Free benefits with your book
This book comes with free benefits to support your learning. Activate them now for instant
access (see the "How to Unlock" section for instructions).
Here's a quick overview of what you can instantly unlock with your purchase:
How to unlock
Scan the QR code (or go to packtpub.com/unlock). Search for this book by name, confirm the
edition, and then follow the steps on the page.
xxxv
Preface

<!-- PDF page 37 -->

Note: Keep your invoice handy. Purchases made directly from Packt don't require one
Share your thoughts
Once you've read Distributed AI Systems, we'd love to hear your thoughts! Scan the QR code
below to go straight to the Amazon review page for this book and share your feedback.
https://packt.link/r/1807301710
Your review is important to us and the tech community and will help us make sure we're
delivering excellent quality content.
Preface
xxxvi

