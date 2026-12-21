# Ticket text report (Part C)

All numbers are printed by `python -m src.train_text`.

## 1. Cleaning (`src/text.py`)

`clean_text(s)`: lowercase -> remove web addresses, order references (`order #ORD000123`, `ORD000123`), @mentions and #hashtags with regular expressions -> remove punctuation and digits -> split into word tokens. `preprocess(s)`: `clean_text`, then remove scikit-learn's English stop words, then **Porter stemming** (NLTK).

| original ticket | clean_text | preprocess |
|---|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verif stuck continu |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |

Check on all 900 tickets: 0 cleaned tickets still contain a digit, punctuation, web address, mention, hashtag or order reference.

### Stemming versus lemmatization on words from this corpus

| word | Porter stem (chosen) | WordNet lemma (verb) |
|---|---|---|
| delivered | deliv | deliver |
| charged | charg | charge |
| received | receiv | receive |
| quality | qualiti | quality |
| pending | pend | pending |

I chose **stemming**. Routing needs only to know that *delivered*, *delivery* and *deliver* are the same signal, not to produce readable words; the stemmer does this with no dictionary download and no part-of-speech guess (WordNet leaves *charged* and *delivered* unchanged unless told they are verbs), and odd stems like *qualiti* do not matter to a classifier.

## 2. Bag of Words and TF-IDF

| matrix | shape | vocabulary size | non-zero cells | zero cells % |
|---|---|---|---|---|
| Bag of Words (CountVectorizer) | 900 x 170 | 170 | 5928 | 96.13 |
| TF-IDF (TfidfVectorizer) | 900 x 170 | 170 | 5928 | 96.13 |

### `tfidf_manual(corpus, doc_index, term)` worked example

Ticket T0353 (row 7): "money got debited from my account but the order was not confirmed, also how many more days will the refund take to reflect, thanks"

Preprocessed tokens (10): `money got debit account order confirm day refund reflect thank`

- tf = count("refund") / total terms = 1 / 10 = 0.100000
- idf = ln(total documents / documents containing "refund") = ln(900 / 129) = ln(6.976744) = 1.942582
- tf-idf = 0.100000 x 1.942582 = **0.194258**
- `tfidf_manual(docs, 7, 'refund')` returns **0.194258** (difference 0.0e+00)

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term | tf-idf |
|---|---|
| confirm | 0.366690 |
| debit | 0.366690 |
| reflect | 0.366690 |
| day | 0.316481 |
| account | 0.261274 |

## 3. Class balance

| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

## 4. Classifier 1: TF-IDF + logistic regression

Split: 720 train / 180 test tickets, stratified on category, `random_state=42`. The TfidfVectorizer (tokenizer = `preprocess`) is fitted inside the pipeline on training tickets only. Saved to `models/ticket_tfidf_v1.pkl`.

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

**Macro-F1: 0.9500**

Confusion matrix (test set):

| true \ predicted | app_account | food_quality | late_delivery | payment_failure | refund_status | wrong_item | row total |
|---|---|---|---|---|---|---|---|
| **app_account** | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| **food_quality** | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| **refund_status** | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| **wrong_item** | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`light_clean` = `clean_text` joined, no stemming or stop-word removal) and encoded with all-MiniLM-L6-v2; the code asserts the matrices have 384 columns (train (720, 384), test (180, 384)).

Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`; `nn.CrossEntropyLoss` on raw logits with integer class indices; **Adam, learning rate 0.001**, full-batch, 200 epochs; loop order zero_grad -> forward -> loss -> backward -> step. Regularization: **dropout 0.3** (randomly silences hidden units so the network cannot rely on a few of them with only 720 training tickets) plus a small **weight decay 0.0001** in Adam. `torch.manual_seed(42)`. Weights saved to `models/ticket_mlp_v1.pt`.

Loss every 10 epochs (test loss is computed in evaluation mode with no gradients, for monitoring only):

| epoch | training loss | test loss | training accuracy |
|---|---|---|---|
| 10 | 1.6916 | 1.6781 | 0.7708 |
| 20 | 1.5242 | 1.5049 | 0.8847 |
| 30 | 1.3018 | 1.2771 | 0.9042 |
| 40 | 1.0498 | 1.0151 | 0.9236 |
| 50 | 0.7937 | 0.7604 | 0.9292 |
| 60 | 0.5861 | 0.5507 | 0.9389 |
| 70 | 0.4283 | 0.4009 | 0.9403 |
| 80 | 0.3355 | 0.3022 | 0.9431 |
| 90 | 0.2653 | 0.2381 | 0.9542 |
| 100 | 0.2189 | 0.1956 | 0.9625 |
| 110 | 0.1934 | 0.1664 | 0.9625 |
| 120 | 0.1671 | 0.1451 | 0.9667 |
| 130 | 0.1457 | 0.1291 | 0.9708 |
| 140 | 0.1363 | 0.1172 | 0.9750 |
| 150 | 0.1261 | 0.1079 | 0.9778 |
| 160 | 0.0961 | 0.1001 | 0.9778 |
| 170 | 0.0961 | 0.0943 | 0.9806 |
| 180 | 0.0874 | 0.0889 | 0.9861 |
| 190 | 0.0781 | 0.0846 | 0.9889 |
| 200 | 0.0752 | 0.0812 | 0.9958 |

Evaluation in `net.eval()` mode under `torch.no_grad()`.

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| app_or_account | 0.9375 | 1.0000 | 0.9677 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9655 | 0.9333 | 0.9492 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 | 30 |

**Macro-F1: 0.9778** (training macro-F1 0.9958)

Confusion matrix (test set):

| true \ predicted | app_account | food_quality | late_delivery | payment_failure | refund_status | wrong_item | row total |
|---|---|---|---|---|---|---|---|
| **app_account** | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| **food_quality** | 0 | 29 | 0 | 0 | 1 | 0 | 30 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| **refund_status** | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| **wrong_item** | 0 | 0 | 0 | 0 | 0 | 30 | 30 |

**Overfitting.** Training loss falls from 1.6916 to 0.0752 and test loss follows it from 1.6781 to 0.0812 without turning upward, so the network has not started to memorise. Training macro-F1 0.9958 versus test 0.9778 is a gap of 0.0181, small, so dropout and weight decay keep overfitting in check.

## 6. Comparison and error analysis

| | TF-IDF + logistic regression | embeddings + MLP |
|---|---|---|
| **macro-F1** | **0.9500** | **0.9778** |
| F1 app_or_account | 0.9180 | 0.9677 |
| F1 food_quality | 0.9655 | 0.9831 |
| F1 late_delivery | 0.9508 | 0.9831 |
| F1 payment_failure | 0.9677 | 1.0000 |
| F1 refund_status | 0.9474 | 0.9492 |
| F1 wrong_or_missing_item | 0.9508 | 0.9836 |

Wrong test predictions (better classifier's errors first):

| ticket | text | true | predicted | classifier | likely cause |
|---|---|---|---|---|---|
| T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | embeddings + MLP | second, distracting complaint: the clause about a wrong item pulls it to wrong_or_missing_item |
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | embeddings + MLP | second complaint about the app crashing outweighs the short refund clause |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | embeddings + MLP | vocabulary overlap: the distractor talks about a refund not credited, the refund_status wording |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | embeddings + MLP | second complaint about a blank promo-code screen reads as an app problem |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF + LR | vocabulary overlap: 'transaction declined ... balance reduced' is payment_failure wording inside a refund ticket |

Errors: TF-IDF + LR 9 of 180, embeddings + MLP 4 of 180.

**Routing choice: embeddings + MLP** (`ROUTING_CLASSIFIER = "mlp"` in `src/text.py`). It has the higher macro-F1 (0.9778 vs 0.9500) and makes fewer errors. Sentence embeddings match meaning rather than exact stems, so a customer who words a complaint differently from the templates is still routed well, and the agent already loads the same embedding model for policy retrieval and memory, so it adds no extra dependency. All of its errors are tickets with a second, distracting complaint, which a single-label router cannot fully resolve; such tickets should be allowed a second queue.

`classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9834560751914978)`.

