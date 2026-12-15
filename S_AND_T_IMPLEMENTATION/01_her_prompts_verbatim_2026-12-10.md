# Her prompts, copied verbatim (2026-12-10)

Two texts. Nothing below is edited.

## 1. The importance-method prompt she had planned to give the implementing chat

Her words about it, 2026-12-10: "here's the importance method prompt I initiallly had in mind" and "the
prompt I was originally going to write for importance methods (there's a caveat)". The caveat, in her words
from the same message: "I was going to wait for default models to be set, but I don't really have time for
that, and I might as well use some placeholders that I plan to change later once I actually define the
defaults, and then wire everything else in in the meantime".

```text
This is going to be a big implementation task. Everything should be self-explanatory, but if its not ask me.

  make sure to reference vocabulary and claude.md

  Make sure to save my initial prompt as the main source of documentation

  I am expanding KIRBy, which currently only functions with tabular data, to work for various sequences/time series datasets. The main things that I tihnk need to be implemented
  (you may find some more) are:
  - Automatic detection of datatype and classification internally into T, S, or V (vector-based, tabular, yes that is confusing with T but we live)
  - Importance scoring methods for S and T
  - Internal and external evaluators for S and T
  - Testing framework for all the new datasets. Now this is a complicated one, because they haven't gone through the intake steps properly. For now, proof-of-concpet, pick the
  most straightforward dataset from S and from T and use that for smoke tests and such. I will go back and check it's been properly implemented (it probably hasn't, it needs
  custom models and views and potentially preprocessing, but that's for later, I'm just testing default capabilities right now)

  Again, let's take options data as an example. I genuinely don't know if this is a good example in reality but just for the sake of me explaining what I want, go with it.
  Presumably, you have some benchmarking source. Some code that you want to benchmark against. KIRBy experiments will be diffeerent, they're way more complicating, they require
  likely different grouping. That's what you'll focus on. Take a look at the intake steps, there's a LOT more at play. Realistially, I'll want to look up what models work best
  with options data, and I'll want to hand-design a bunch of new features/views about options that dervive from other modelling or even day trading signals. That's out of scope
  for you. You just need to wire it in correctly. Do the necessary preprocesing, try to replicate the source's process to the best of your ability, while using MY default models
  and my splitting and everything. But the data loader and the basic preprocessing steps should be the same. I expect to get sligly worse than the benchmark (if I used the same
  models) because of my extra folds. That's fine. But only slightly worse. But all the extra work, that's for a chat dedicated to options data specifically. You're just wiring in
  the basic shit

  I have marked full and fast tier in my documentation, so again, it should be ready to go

  The one last thing is the importance scoring method. Wire everything in, I'll have to do a hybrid search (on the server, we'll queue up a job), we'll have to limit the number of
  models to the fast tier. I need ot figure out which importance methods to keep, ideally only 2-4. I mean hell if I found 1 that was the best across the board that would be the
  best case scenario. But I don't have high hopes

  I am a bit worried about runningt he importance scoring full scale. So include a timeout if something is taking too long
```

## 2. Her message of 2026-12-10 that asked for this folder (her own sentences only)

```text
while I wait for these I would like to get back to the main point of this - implementation for S and T models

So i actually don't want this chat to do it, since I want you to focus your energy on getting those default models set

But you have a LOT of importance context IF you sufficiently read the chat logs THOROUGHLY
We had to do this recently - reset to thinking about getting S and T implemented in the KIRBy framework.

What I want from you now: add to the documentation, find any gaps, read through things, make sure everything isi implementation ready. I'm going to throw a lot of information at you, so be prepared.

Take your time with it, I recommend a workflow to look through everything (paper 2 outline, this chat's log, this chat's documentation, what you know on S and T, the prompt I was originally going to write for importance methods (there's a caveat))

I was going to wait for default models to be set, but I don't really have time for that, and I might as well use some placeholders that I plan to change later once I actually define the defaults, and then wire everything else in in the meantime

I need you to record my documentation, I've been creating it manually because I was unhappy with how you were handling things, but I think it's time to pass it off. FIRST STEP should be to copy it directly

Again I'm not asking you to implement anything, I am asking you to get all the documentation together to prepare anoher chat to implement S and T pipelines in the KIRBy framework

There are a few other important things that need to be further testeed, but I need the framework in place to test them
1. Importance methods - I did this for vector-based KIRBy. It's in some framework experiments (set of experiments to determinal KIRBy settings like which importance methods I use or which allocation methods...) But I need new importance scoring methods for S and T models (since it has to process the input differently) and subsequently, I'll need to test which I want. In a perfect world, one would be superior across all datasets. We live in reality, so I'm hoping to cut it down to 3 like vector-based input (3 for S and 3 for T)
2. Transformations into vectors - see description - I'll need to actually test which transformations work. Same as (1), I'll need a set of framework experiments

For the framework experiments, likely based on the results of the default model search, I'll select a set of datasets, endpoints, and views that I can test (1) and (2) with. I don't need to test everything, but that should give me a sense of which methods work overall. The whole KIRBy process is supposed to be as generalised as possible, but I can only have so many items in my search space.

Don't be afraid to use tokens, be precise, use a workflow. I gave you a LOT
```
