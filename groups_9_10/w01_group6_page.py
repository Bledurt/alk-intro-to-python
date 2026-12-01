"""Group 6 - More data or a bigger network?
"""More data or a bigger network?

Card 6 of classes 9+10. Our page follows the class plan:
1 What we built  ·  2 Our answer + the proof  ·  Try it yourself  ·  3 Is our number real?
"""
import pandas as pd
import streamlit as st

from ml_base import load_digits_table
from w01_group6_data_hunger import DataHunger


@st.cache_resource                     # 24 networks take ~10 s - train them ONCE, not on every click
def run_experiments():
    return DataHunger(load_digits_table()).fit()


@st.cache_data                         # bigger_network() trains a new network on every call - once per size is enough
def big_network(n_train):
    return run_experiments().bigger_network(n_train)


with st.spinner("Training 24 neural networks (only on the first visit)..."):
    hunger = run_experiments()
test = hunger.table("test_acc")
train = hunger.table("train_acc")
small, big = hunger.sizes[0], hunger.sizes[-1]
tiny, huge = hunger.neurons[0], hunger.neurons[-1]

st.title("🍽️ More data or a bigger network?")
st.caption("Card 6 · Classes 9+10 · w01 · Team: Katsiaryna, Alesia, Jakub")

st.header("1️⃣ What we built")
st.markdown(
    f"""
Our digit-reading network makes mistakes. The board can pay for **more handwritten examples**
or for a **bigger network**. We tested both - **{len(test.index) * len(test.columns)} networks**
(`MLPClassifier`, one hidden layer):

- **training images:** {", ".join(f"{n:,}" for n in hunger.sizes)}
- **neurons:** {", ".join(str(h) for h in hunger.neurons)}

Every network takes the same exam: **{hunger.n_test_} test images it has never seen** (the exam never changes - only the training does).
"""
)

st.header("2️⃣ Our answer: more data")
col1, col2, col3 = st.columns(3)
col1.metric(f"{small} images, {huge} neurons", f"{test.loc[small, huge]:.1%}",
            help="the biggest network with the least data")
col2.metric(f"{big:,} images, {tiny} neurons", f"{test.loc[big, tiny]:.1%}",
            help="the smallest network with the most data")
col3.metric(f"{big:,} images, {huge} neurons", f"{test.loc[big, huge]:.1%}", help="the best of both")

st.markdown(
    f"""
- **With {small} images, a bigger network does not help:** 16, 64 or 256 neurons all end at
  ~{test.loc[small, 16]:.0%} - and every one of them scores **100% on its training images**. It memorises; it does not learn.
- **More data helps every network:** each line in the chart goes up, all the way to {big:,} images.
- **The exception - a network that is far too small:** {tiny} neurons cannot even learn the training images
  ({train.loc[big, tiny]:.0%} on them). Going from {tiny} to 16 neurons is a big step; from 64 to {huge} is ~1 point.

**Advice for the board:** a network of 16-64 neurons is enough - spend the money on **more examples**.
"""
)
curve = test.rename(columns=lambda h: f"{h} neurons")
curve.index.name = "training images"
st.line_chart(curve, x_label="training images", y_label="test accuracy")

need90, need95 = hunger.images_needed(0.90), hunger.images_needed(0.95)
col1, col2 = st.columns(2)
col1.metric("Images needed for 90% (64 neurons)", f"{need90:,}" if need90 else "more than we have")
col2.metric("Images needed for 95% (64 neurons)", f"{need95:,}" if need95 else "more than we have")

st.header("🎛️ Try it yourself")
st.markdown("Pick where the shop is today. What helps more - the next bigger data or the next bigger network?")
left, right = st.columns(2)
n = left.select_slider("Training images we have", options=hunger.sizes, value=200)
h = right.select_slider("Neurons in our network", options=hunger.neurons, value=16)
answer = hunger.compare(n, h)

col1, col2, col3 = st.columns(3)
col1.metric("Today", f"{answer['now']:.1%}")
if answer["more_data"] is None:
    col2.metric("More data", "-", help="we already use all training images")
else:
    col2.metric(f"More data ({answer['next_images']:,} images)", f"{answer['more_data']:.1%}",
                f"{(answer['more_data'] - answer['now']) * 100:+.1f} points")
if answer["bigger_net"] is None:
    col3.metric("Bigger network", "-", help="this is our biggest network")
else:
    col3.metric(f"Bigger network ({answer['next_neurons']} neurons)", f"{answer['bigger_net']:.1%}",
                f"{(answer['bigger_net'] - answer['now']) * 100:+.1f} points")
verdict = {"more data": "📚 **More data** helps more here.",
           "bigger network": "🧠 A **bigger network** helps more here.",
           "tie": "🤝 **A tie** - the difference is at most one test image.",
           "nothing to try": "🏁 This is our biggest experiment - to know more we would need new data."}
st.markdown(verdict[answer["winner"]])

if st.checkbox(f"Also train a much bigger network (2 layers × 256 neurons) on {n:,} images"):
    with st.spinner("Training the big network (only once per size)..."):
        big_acc = big_network(n)
    st.metric(f"2 × 256 neurons, {n:,} images", f"{big_acc:.1%}",
              f"{(big_acc - hunger.accuracy(n, 64)) * 100:+.1f} points vs our 64-neuron network")

with st.expander("All the numbers"):
    st.write("Test accuracy (rows = training images, columns = neurons):")
    st.dataframe(test.style.format("{:.1%}"))
    st.write("Training accuracy - 100% means the network has memorised its training images:")
    st.dataframe(train.style.format("{:.1%}"))

st.header("3️⃣ Is our number real?")
st.markdown(
    f"""
- **One test image = {1 / hunger.n_test_:.2%}.** Differences of 1 point are only ~4-5 images - the 64 vs {huge} neurons
  difference is that small. The big jumps (more data, or {tiny} → 16 neurons) are real.
- **One split, one random seed.** Another seed changes the numbers by about a point; the shape of the chart stays.
- All 1,797 images come from **13 people**. More images *from the same 13 people* is not the same as images from new customers.
- More data is not free either: somebody has to write and label every new example. A bigger network only costs
  training time (the {huge}-neuron network on all images: {hunger.table("seconds").loc[big, huge]:.1f} s).
- **What the AI got wrong:** we asked Copilot for "a loop that trains the network on 50, 100, ... images". It wrote
  `train_test_split(X, y, train_size=n)` **inside** the loop - so every network got a **different exam**
  (50 training images → 1,747 test images, 800 → 997), and the curve wobbled up and down. Nothing crashed, the numbers
  just looked strange. **Fixed:** the test images are split off **once**, before the loop; the smaller training sets are
  the first *n* images of one fixed shuffled order of the training part only. *Same exam for everybody - or the comparison is not fair.*
"""
)
