import random
from typing import Any, List
from sentence_transformers import SentenceTransformer, util


class Context_Filter:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.top_k: int = 3
        self.ranking_metric: str = "max"
        self.allowed_ranking_metric = ["max", "mean", "random"]

    def configure(self, top_k: int | None = None, ranking_metric: str | None = None):
      if top_k is not None:
        self.top_k = top_k
        if ranking_metric is not None:
          normalised = ranking_metric.strip().lower()
          self.ranking_metric = normalised if normalised in self.allowed_ranking_metric else "max"
            
    def _text_to_vector_embeddings(self, text: str) -> Any:
        return self.model.encode(text, convert_to_tensor=True)

    def _array_to_vector_embeddings(self, array: List[str]) -> Any:
        return self.model.encode(array, convert_to_tensor=True)

    def _compute_cosine_similarity(self, target_embedding: Any, sentence_embeddings: Any) -> List[float]:
        return util.cos_sim(target_embedding, sentence_embeddings)[0].tolist()

    def _get_rank_score(self, question_embeddings: Any, facts: List[str]) -> float:
        if not facts:
            return 0.0

        facts_embeddings = self._array_to_vector_embeddings(array=facts)
        similarities = self._compute_cosine_similarity(
            target_embedding=question_embeddings,
            sentence_embeddings=facts_embeddings,
        )
        # Score by the single best-matching sentence in the passage
        if self.ranking_metric == "max":
            score = max(similarities)

        elif self.ranking_metric == "random":
            score = random.uniform(0.0, 1.0)

        elif self.ranking_metric == "mean":
            score = float( sum(similarities) / len(similarities))
        else:
            score = max(similarities)
        
        return score

    def retrieve_passages(self, question: str, context: dict[str, Any] | list[Any]) -> list[list[Any]]:
            if isinstance(context, dict):
                passages = list(zip(context.get("title", []), context.get("sentences", [])))
            else:
                passages = context

            question_embeddings = self._text_to_vector_embeddings(text=question)

            scored_passages = [
                (
                    self._get_rank_score(
                        question_embeddings=question_embeddings,
                        facts=sentences,
                    ),
                    [title, sentences],
                )
                for title, sentences in passages
            ]

            scored_passages.sort(key=lambda item: item[0], reverse=True)

            # Returns top_k items as [title, sentences]
            return [passage for _, passage in scored_passages[:self.top_k]]


if __name__ == "__main__":
    context_filter = Context_Filter()

    q = "Were Scott Derrickson and Ed Wood of the same nationality?"
    context = [
      [
        "Adam Collis",
        [
          "Adam Collis is an American filmmaker and actor.",
          " He attended the Duke University from 1986 to 1990 and the University of California, Los Angeles from 2007 to 2010.",
          " He also studied cinema at the University of Southern California from 1991 to 1997.",
          " Collis first work was the assistant director for the Scott Derrickson's short \"Love in the Ruins\" (1995).",
          " In 1998, he played \"Crankshaft\" in Eric Koyanagi's \"Hundred Percent\"."
        ]
      ],
      [
        "Ed Wood (film)",
        [
          "Ed Wood is a 1994 American biographical period comedy-drama film directed and produced by Tim Burton, and starring Johnny Depp as cult filmmaker Ed Wood.",
          " The film concerns the period in Wood's life when he made his best-known films as well as his relationship with actor Bela Lugosi, played by Martin Landau.",
          " Sarah Jessica Parker, Patricia Arquette, Jeffrey Jones, Lisa Marie, and Bill Murray are among the supporting cast."
        ]
      ],
      [
        "Tyler Bates",
        [
          "Tyler Bates (born June 5, 1965) is an American musician, music producer, and composer for films, television, and video games.",
          " Much of his work is in the action and horror film genres, with films like \"Dawn of the Dead, 300, Sucker Punch,\" and \"John Wick.\"",
          " He has collaborated with directors like Zack Snyder, Rob Zombie, Neil Marshall, William Friedkin, Scott Derrickson, and James Gunn.",
          " With Gunn, he has scored every one of the director's films; including \"Guardians of the Galaxy\", which became one of the highest grossing domestic movies of 2014, and its 2017 sequel.",
          " In addition, he is also the lead guitarist of the American rock band Marilyn Manson, and produced its albums \"The Pale Emperor\" and \"Heaven Upside Down\"."
        ]
      ],
      [
        "Doctor Strange (2016 film)",
        [
          "Doctor Strange is a 2016 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Walt Disney Studios Motion Pictures.",
          " It is the fourteenth film of the Marvel Cinematic Universe (MCU).",
          " The film was directed by Scott Derrickson, who wrote it with Jon Spaihts and C. Robert Cargill, and stars Benedict Cumberbatch as Stephen Strange, along with Chiwetel Ejiofor, Rachel McAdams, Benedict Wong, Michael Stuhlbarg, Benjamin Bratt, Scott Adkins, Mads Mikkelsen, and Tilda Swinton.",
          " In \"Doctor Strange\", surgeon Strange learns the mystic arts after a career-ending car accident."
        ]
      ],
      [
        "Hellraiser: Inferno",
        [
          "Hellraiser: Inferno (also known as Hellraiser V: Inferno) is a 2000 American horror film.",
          " It is the fifth installment in the \"Hellraiser\" series and the first \"Hellraiser\" film to go straight-to-DVD.",
          " It was directed by Scott Derrickson and released on October 3, 2000.",
          " The film concerns a corrupt detective who discovers Lemarchand's box at a crime scene.",
          " The film's reviews were mixed."
        ]
      ],
      [
        "Sinister (film)",
        [
          "Sinister is a 2012 supernatural horror film directed by Scott Derrickson and written by Derrickson and C. Robert Cargill.",
          " It stars Ethan Hawke as fictional true-crime writer Ellison Oswalt who discovers a box of home movies in his attic that puts his family in danger."
        ]
      ],
      [
        "Deliver Us from Evil (2014 film)",
        [
          "Deliver Us from Evil is a 2014 American supernatural horror film directed by Scott Derrickson and produced by Jerry Bruckheimer.",
          " The film is officially based on a 2001 non-fiction book entitled \"Beware the Night\" by Ralph Sarchie and Lisa Collier Cool, and its marketing campaign highlighted that it was \"inspired by actual accounts\".",
          " The film stars Eric Bana, \u00c9dgar Ram\u00edrez, Sean Harris, Olivia Munn, and Joel McHale in the main roles and was released on July 2, 2014."
        ]
      ],
      [
        "Woodson, Arkansas",
        [
          "Woodson is a census-designated place (CDP) in Pulaski County, Arkansas, in the United States.",
          " Its population was 403 at the 2010 census.",
          " It is part of the Little Rock\u2013North Little Rock\u2013Conway Metropolitan Statistical Area.",
          " Woodson and its accompanying Woodson Lake and Wood Hollow are the namesake for Ed Wood Sr., a prominent plantation owner, trader, and businessman at the turn of the 20th century.",
          " Woodson is adjacent to the Wood Plantation, the largest of the plantations own by Ed Wood Sr."
        ]
      ],
      [
        "Conrad Brooks",
        [
          "Conrad Brooks (born Conrad Biedrzycki on January 3, 1931 in Baltimore, Maryland) is an American actor.",
          " He moved to Hollywood, California in 1948 to pursue a career in acting.",
          " He got his start in movies appearing in Ed Wood films such as \"Plan 9 from Outer Space\", \"Glen or Glenda\", and \"Jail Bait.\"",
          " He took a break from acting during the 1960s and 1970s but due to the ongoing interest in the films of Ed Wood, he reemerged in the 1980s and has become a prolific actor.",
          " He also has since gone on to write, produce and direct several films."
        ]
      ],
      [
        "The Exorcism of Emily Rose",
        [
          "The Exorcism of Emily Rose is a 2005 American legal drama horror film directed by Scott Derrickson and starring Laura Linney and Tom Wilkinson.",
          " The film is loosely based on the story of Anneliese Michel and follows a self-proclaimed agnostic who acts as defense counsel (Linney) representing a parish priest (Wilkinson), accused by the state of negligent homicide after he performed an exorcism."
        ]
      ]
    ]

    sp = []
    top_context = context_filter.retrieve_passages(question=q, context=context)

    for context in top_context:
        sp.append(context[0])

    print(f"SP: {sp}")