"""Published OpenCity Hyderabad hourly AQI resource manifest, 2017–2023."""
BASE='https://newdata.opencity.in/dataset/7a729fcc-f39e-498d-a577-1393a6e873b7/resource/'
ENTRIES=[
('Bollaram Industrial Area','987e513c-a512-4246-aa78-813d897693ac','3ada2319-b74c-423d-b9d5-47c1639d7988'),
('Central University','14f1d951-10f6-4636-b128-d9efb958f457','6ac23909-9a45-4c09-8c1f-a7d1bc5b3f4d'),
('ECIL Kapra','59c39101-c9de-4a75-90d8-2eac2be2609b','9c2add04-8e45-4186-b76f-f65d4feb237a'),
('IDA Pashamylaram','786ce63d-8046-419a-a1a6-69b8fae0e5d1','547bd8c3-8022-4c35-8d5c-ed19d80712d0'),
('ICRISAT Patancheru','2327b689-9f8b-4ed2-ba3a-6e1c76ef89fe','e83d0dba-7914-4d14-b889-3db7684ea5cd'),
('IITH Kandi','3099e1db-6f06-4f7a-ac26-b18a9ac09190','e056874a-59d2-4385-80b7-8027af67f85f'),
('Kokapet','53f67994-b45a-42fd-b9c2-bdda7c32e073','17226f5a-ccd0-4439-8fff-abdb5e618a85'),
('Kompally Municipal Office','e46f2dc9-c2df-4fe2-b1ab-e57df246c8f8','28932444-30e8-4937-bdfe-875c29a50865'),
('Nacharam TSIIC IALA','3a738508-2612-40e2-8f26-9f5b491769f5','ac27da56-101e-4caa-a607-353ad05dd7fe'),
('New Malakpet','64ae1a4e-3490-46a9-ac6c-ee45365712d3','17b80ce4-26e7-4de3-8574-280539b826e6'),
('Ramachandrapuram','71b917d9-4c9c-48f4-b224-8b8eb28b3ad0','8ad84eca-f9e0-4359-88ad-8ca5ab60604b'),
('Sanathnagar','c6b9f92d-e007-4115-a28d-8b7c40a86f6f','4a65fc9e-830f-452c-a88c-4bf7dac90bbe'),
('Somajiguda','f30cc32b-9a60-4a28-a8f6-f2f580bbc28a','703aecfe-555b-448e-a6b9-72ddf120f1ec'),
('Zoo Park','5677201c-73e1-497d-bde4-15bb73fc917e','778d4eed-44be-4fe5-8e0a-88a01247b062'),
]
RESOURCES=[{'station':n,'id':i,'path':i+'.csv','source':BASE+i+'/download/'+f+'.csv'} for n,i,f in ENTRIES]
