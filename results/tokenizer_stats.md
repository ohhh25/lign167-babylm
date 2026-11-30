# Tokenizer statistics

| tokenizer | vocab | train tokens | train words | fertility (tok/word) train | val tokens | val words | fertility val |
|---|---|---|---|---|---|---|---|
| bpe | 16384 | 14,643,152 | 9,795,145 | 1.4949 | 307,920 | 204,855 | 1.5031 |
| unigram | 16384 | 17,970,177 | 9,795,145 | 1.8346 | 378,107 | 204,855 | 1.8457 |

Shared vocabulary entries: 7990 (Jaccard 0.322)

## Example segmentations (word preceded by a space; `|` = token boundary)

| word | BPE | Unigram |
|---|---|---|
| unhappiness | \|un\|ha\|pp\|iness | \|unhapp\|iness |
| unbelievable | \|un\|belie\|vable | \|unbelievabl\|e |
| teachers | \|teachers | \|teacher\|s |
| walked | \|walked | \|walk\|ed |
| walking | \|walking | \|walking |
| nationalization | \|national\|ization | \|national\|ization |
| rethinking | \|re\|th\|inking | \|\|re\|think\|ing |
| carefully | \|carefully | \|careful\|ly |
| children's | \|children\|'s | \|children\|'s |
| doggies | \|dogg\|ies | \|doggie\|s |
| butterflies | \|butterflies | \|butterfl\|ies |
| uncomfortable | \|uncomfortable | \|uncomfortabl\|e |
| misunderstanding | \|misunder\|standing | \|\|misunderstanding |
| happily | \|happily | \|happi\|ly |
| played | \|played | \|played |
| goes | \|goes | \|goes |
| went | \|went | \|went |
| mommy | \|mommy | \|momm\|y |
| kitty | \|kitty | \|kitty |
| antidisestablishmentarianism | \|ant\|id\|is\|est\|ab\|lish\|ment\|ari\|an\|ism | \|anti\|d\|is\|est\|a\|bli\|s\|h\|ment\|ari\|a\|nism |

## Example sentences

- `The keys to the cabinet are on the table.`
  - bpe: `The|keys|to|the|cabinet|are|on|the|table|.`
  - unigram: `The|keys|to|the|cabinet|are||on|the|table|.`
- `Mommy, can I have more tapioca please?`
  - bpe: `Mommy|,|can|I|have|more|tapioca|please|?`
  - unigram: `Mommy|,|can||I|have|more|tapi|oca|please|?`
- `She was unhappily rethinking her unbelievable mistakes.`
  - bpe: `She|was|un|ha|pp|ily|re|th|inking|her|un|belie|vable|mistakes|.`
  - unigram: `She|was|unhapp|ily||re|think|ing|her|unbelievabl|e|mistakes|.`
