# Hit or Miss (1/4): My Model Scored 80%. In Real Games, It Did No Better Than Chance

### A League of Legends spell, one screenshot, and a first lesson in measuring a model

> Part 1 of 4 of the series *Hit or Miss*. Also on Medium: [My Model Scored 80%. In Real Games, It Did No Better Than Chance](https://medium.com/p/54bdb475a937). All parts: [README](../README.md#the-series).

*In November 2025, my first model told me whether a League of Legends spell had hit its target, with 81% accuracy. A year later I measured the same recipe properly: it was worth 66%. A better model, trained on the same images, reached 80% on its own test images. Then I showed it real games, and it did no better than chance. This series tells the way back up, in four parts. It ends between 80% and 88% balanced accuracy on games the model had never seen, where chance is 33%. This first part covers the question, the first attempt, and what was wrong with its numbers.*

![Cover](figures/cover_ep1.jpg)

---

## The problem: one spell, one question

**League of Legends**, for those who have never played: two teams of five fight on a map seen from above, and win by destroying the enemy base. Each player controls one character, a *champion*, with four main spells on the Q, W, E and R keys. Some of these spells, called **skillshots**, travel in a straight line and can be dodged: you aim, you fire, and the opponent only has to step aside. Landing one means guessing where the opponent will be a moment later, from the way they usually dodge.

I play a champion named **Lux**, and her whole game rests on one skillshot: her Q, *Light Binding*, a ball of light that crosses about half the screen in roughly one second. If it touches an enemy, it roots them in place and the rest of the combo follows. If it does not, Lux is alone and very fragile.

Here are two casts from my own games, slowed down: on the left the spell lands, on the right it misses.

![One spell, two endings](figures/02b_hit_miss.gif)

So the question after every game is simple: **how many of my Qs actually landed, and which ones?**

The game answers half of it. Riot's public API gives one total per match: how many skillshots a player landed. I found nothing in it that says *which* cast hit. In one student study, two people had to re-watch each replay and count by hand.

So the project is this: give a model **one screenshot**, and let it choose between three answers.

![The three classes: HIT, MISS, IDLE](figures/02_classes.jpg)

- **HIT**: the spell is connecting with a target.
- **MISS**: the spell is in flight and will touch nobody.
- **IDLE**: no Q on screen.

The hard part is the second line: a miss is a picture of something that *does not happen*.

## What already exists

Before writing this article, I looked for people who had already solved this. I did not find a published project that labels each cast of a skillshot as hit or miss from pixels, which does not prove none exists. The closest one is a 2018 blog post by Michael Sugimura. He detects the champion Ahri and two of her skillshots, counts the casts in replays, and ends on the next problem: how to tell whether a skillshot hit.

![Related work](figures/t1_related_work.png)

Two findings match what I learned the hard way.

**How you split the data can matter more than the model.** Luo and colleagues classify single Dota 2 frames into ten events and reach 99.8% with transfer learning. But their split is random over frames, so near-identical neighbours can sit in both training and test. The authors say themselves that this may inflate the score.

**Time helps, a lot.** In tennis, the E2E-Spot model finds the exact frame of a ball contact with a score of 96.1 out of 100 (mAP, a standard detection metric). Without its two temporal modules, it drops to 60.1. So a single screenshot is the hard version of the problem. I knew it from the start: my own notes already asked the question, one image or a sequence?

Broadly, there are six ways to approach the problem:

![Six ways to approach the problem](figures/t2_methods.png)

I chose the simplest family that can learn what the spell looks like: **image classification with pretrained networks**. Such a network, or *backbone*, has already learned to see on ordinary images, often millions of them. I either keep it frozen, or let it adapt to my images, which is called *fine-tuning*.

---

## The first attempt: the 81% that was not there

A word of context: I am a data scientist, and my daily work is on text (NLP). This project was my first step into computer vision, and the first attempt shows it.

The first dataset is modest: **271 screenshots**, all taken on the same evening in the game's practice tool, against a motionless dummy. A small network, MobileNetV2, pretrained on the ImageNet photo collection, got 22 out of 27 test images right. 81%, and I was happy with it.

A year later, I reopened the notebook, kept the recipe, and only changed the way I measured it.

![The same recipe, measured four ways](figures/05_honest_evaluation.png)

Three things went wrong with that number:

- **27 images is not a test set.** One image is worth 3.7 points. Three new runs that differ only by their random *seed* give 63%, 67% and 70%.
- **The test set leaked.** 10 of the 27 test images had a near twin in training, taken seconds apart. When I cut the data in five parts and test each one in turn, keeping those twins together brings the score from 77% to 71%.
- **The evening drifted.** Testing on a stretch of the evening the model has never seen gives **66%**, against 48% for a model that always answers IDLE.

I then built a better model within that small world. Another network, EfficientNet-B0, kept frozen and fed with larger images, with a simple linear classifier on top, reached **80%**. It was the pick of 60 combinations, so that figure is flattering.

## In real games, the model sees nothing

Then I did what I should have done on day one. I recorded nine of my own games and ran that 80% model on them, with no retraining.

![Practice tool against real games](figures/04_domain_shift.jpg)

In real games most frames are idle, so plain accuracy misleads: always answering IDLE would be right 65% of the time. From here on I use **balanced accuracy**, the average of the success rates on each class. With three classes, chance is 33%.

**The model scored 33.5%.** (Its plain accuracy, 61%, was below that of always answering IDLE.) It recognised 8.1% of the hits, 0.9% of the misses and 91.6% of the idle frames.

The spell had not changed. Everything around it had: a snowy map instead of a green one, a full interface, minions, nine other champions and their own fireworks. This is **domain shift**, and it is not reserved for games. On iWildCam, a benchmark of animals photographed by camera traps, a standard ResNet-50 scores 47.1 on known cameras and 30.8 on new ones (macro F1, out of 100). A new game was my new camera, and 80% in the practice tool said nothing about real games.

---

## Next: a real dataset, and a second number that was too good

That 80% had been measured on images that look nothing like a real game. The next step was to build a dataset from my own games, without spending my evenings labelling video, and to compare eleven pretrained networks on it. The first result was a wonderful 83%. It did not survive either, because of a colour shift that no eye can see. That is part 2.

---

*Code, results and a small masked sample of images: [github.com/davyd-bayard/lux-q-vision](https://github.com/davyd-bayard/lux-q-vision). The full dataset stays private, because it shows other players. Chat and player names are masked in every figure.*

*Hit or Miss was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.*

### References

- [Doan, Hoang and Hoang, Lag of Legends, WPI, 2017](https://web.cs.wpi.edu/~claypool/iqp/league-lag/iqp-final-project.pdf)
- [Sugimura, Tracking Faker's Skillshots with AI, 2018](https://medium.com/@michaelsugimura/tracking-fakers-skillshots-with-ai-8cf7d8a3bc90)
- [Luo, Guzdial and Riedl, Making CNNs for Video Parsing Accessible, 2019](https://arxiv.org/abs/1906.11877)
- [Lin and Liu, Movement Hacks in Video Games using Visual Input Only, CS231n, 2024](https://cs231n.stanford.edu/2024/papers/movement-hacks-in-video-games-using-visual-input-only.pdf)
- [Ringer, Nicolaou and Walker, Autohighlight, 2022](https://repository.cyi.ac.cy/bitstream/CyI/1884/1/Autohighlight%20Highlight%20detection%20in%20League%20of%20Legends%20esports%20broadcasts%20via%20crowd-sourced%20data.pdf)
- [Huang et al., TrackNet, 2019](https://arxiv.org/abs/1907.03698)
- [Hong et al., E2E-Spot, 2022](https://arxiv.org/abs/2207.10213)
- [Koh et al., WILDS, 2020](https://arxiv.org/abs/2012.07421) and its [leaderboard](https://wilds.stanford.edu/leaderboard/)
- [Kapoor and Narayanan, Leakage and the Reproducibility Crisis, 2022](https://arxiv.org/abs/2207.07048)

*AI assistance: AI agents (Claude) helped me find the errors in my own numbers, the ones this series is about. They also wrote much of the code. English is not my first language, and they helped me write this series in it. Details are in the repository.*
