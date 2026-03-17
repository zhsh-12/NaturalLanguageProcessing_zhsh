# import nltk
# nltk.download('wordnet') #先下载词典

from nltk.corpus import wordnet

#获得car的同义词
print(wordnet.synsets('car'))
#[Synset('car.n.01'), Synset('car.n.02'), Synset('car.n.03'), Synset('car.n.04'), Synset('cable_car.n.01')]

#指定某个car作为参数
car = wordnet.synset('car.n.01')
print(car) #Synset('car.n.01')
print(car.definition()) #定义：a motor vehicle with four wheels; usually propelled by an internal combustion engine
print(car.lemma_names()) #同义词：['car', 'auto', 'automobile', 'machine', 'motorcar']

#获得上位词
print(car.hypernym_paths()[0])
#[Synset('entity.n.01'), Synset('physical_entity.n.01'), Synset('object.n.01'), Synset('whole.n.02'), Synset('artifact.n.01'), 
# Synset('instrumentality.n.03'), Synset('container.n.01'), Synset('wheeled_vehicle.n.01'), Synset('self-propelled_vehicle.n.01'),
# Synset('motor_vehicle.n.01'), Synset('car.n.01')]

#计算语义相似度
car = wordnet.synset('car.n.01')
novel = wordnet.synset('novel.n.01')
dog = wordnet.synset('dog.n.01')
motorcycle = wordnet.synset('motorcycle.n.01')
print(car.path_similarity(novel)) #0.05555555555555555
print(car.path_similarity(dog)) #0.07692307692307693
print(car.path_similarity(motorcycle)) #0.3333333333333333